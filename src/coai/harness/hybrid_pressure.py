"""Measure hybrid video checkpoint placement under decoder eviction pressure.

A matching token prefix can end between saved Gated DeltaNet states.
Replaying these tokens restores the convolution history and recurrent
matrix before a branch can continue. This harness checks actual work
inside the first decoder layer and measures independent unpadded histories.

https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median

import torch

from ..generation import MultimodalPrefixCache
from ..inference import QwenVLBatcher, QwenVLCacheGeometry
from ..models import AutoConfig, AutoModelForImageTextToText
from ..models.vision_language.qwen3_5_vl import Qwen3_5Processor, Video
from ..models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor
from .hybrid_edits import add_edits, burst_offsets, edit_turns, measure_state_copies
from .paged_suffix import _reading, _start
from .prefix_pressure import _VisionWork
from .qwen_batches import _reference
from .retained import _TOL, _check


_PROCESSORS = {"qwen3_5": Qwen3_5Processor, "qwen3_5_moe": Qwen3_5MoeProcessor}
_CHECKPOINTS = ("all", "media", "adaptive", "terminal")
_BOUNDED = ("bounded", "budgeted")
_COPY_FIELDS = ("written_recurrent_bytes", "restored_recurrent_bytes", "relaxed_rows", "unretained_rows")
_EVICTIONS = ("lru", "fifo", "lfu", "tlru")
_TURNS = (
    ("a", "original"), ("a", "original"), ("a", "frame"), ("b", "original"),
    ("a", "retime"), ("a", "original"), ("b", "frame"), ("a", "extend"),
)
_FIELDS = ("attention_bytes", "recurrent_bytes", "hidden_bytes")
_BLOCK = 16
_EXTRA = 8


def _validate(family, device, length, max_bytes, max_feature_bytes, max_prefill_tokens, seed,
              repeats, eviction_policies, threshold_tokens):
    if not isinstance(family, str) or family not in _PROCESSORS:
        raise ValueError("Expected qwen3_5 or qwen3_5_moe")
    if any(type(n) is not int or n < 1 for n in (length, max_bytes, repeats)):
        raise ValueError("length, max_bytes and repeats must be positive integers")
    if any(type(n) is not int or n < 0 for n in (max_feature_bytes, threshold_tokens)):
        raise ValueError("Feature bytes and the tail threshold must be nonnegative integers")
    if max_prefill_tokens is not None and (
        type(max_prefill_tokens) is not int or max_prefill_tokens < _BLOCK
    ):
        raise ValueError("max_prefill_tokens must hold a whole 16-token text block")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    if not isinstance(eviction_policies, (tuple, list)) or not eviction_policies or any(
        policy not in _EVICTIONS for policy in eviction_policies
    ) or len(set(eviction_policies)) != len(eviction_policies):
        raise ValueError("Select a nonempty list of distinct eviction policies")
    try:
        target = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Use CPU or an available CUDA device") from exc
    if target.type == "cpu":
        return torch.device("cpu")
    if target.type != "cuda" or not torch.cuda.is_available() or (
        target.index is not None and target.index >= torch.cuda.device_count()
    ):
        raise ValueError("Use CPU or an available CUDA device")
    return target


def _fixture(family, device, length, seed, *, offsets=None, answers=1):
    """Prepare native full-clip eager oracles and an independent SDPA model."""
    cfg = AutoConfig.for_model(family, attention_backend="sdpa")
    context = max(cfg.text_config.max_position_embeddings, length + 256)
    cfg = replace(cfg, text_config=replace(cfg.text_config, max_position_embeddings=context))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(cfg).eval()
        eager = AutoModelForImageTextToText.from_config(replace(cfg, attention_backend="eager")).eval()
        eager.load_state_dict(model.state_dict(), strict=True)
    model.to(device=device, dtype=torch.float32)
    eager.to(device=device, dtype=torch.float32)
    proc = _PROCESSORS[family](cfg)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    text = torch.randint(32, 96, (length,), generator=rng, device="cpu").tolist()
    image = torch.randn(3, 16, 24, generator=rng, device="cpu", dtype=torch.float32)
    frames = torch.randn(5, 3, 16, 24, generator=rng, device="cpu", dtype=torch.float32)
    rows = {}
    for name in ("original", "frame", "retime", "extend"):
        clip = frames.clone()
        if name == "frame":
            clip[2].neg_()
        stamps = [[5], [6, 8] if name == "retime" else [6], [7]]
        tail = [8, 9] + (list(range(60, 60 + _EXTRA)) if name == "extend" else [])
        rows[name] = [[text, image, [32], Video(clip, stamps), tail], [[0, 2, 3]]]
    if offsets:
        add_edits(rows, offsets)
    for i in range(1, answers):
        first, companion = rows["original"]
        rows[f"answer_{i}"] = [[*first[:-1], [8, 9 + i]], companion]
    gold = {key: _reference(eager, proc, group, device) for key, group in rows.items()}

    # A second row pauses while the first has a hole in its text suffix.
    # Rebuild the resulting histories from original pixels, without any
    # checkpoint, to catch a stale matrix with plausible next-token logits.
    ids = torch.tensor([[43, 44, 45], [46, 47, 48]], device=device)
    mask = torch.tensor([[1, 0, 1], [0, 0, 0]], device=device, dtype=torch.bool)
    histories = [[*rows["original"][0], [43, 45]], rows["original"][1]]
    advanced = _reference(eager, proc, histories, device)
    order = (1, 0, 0)
    answers = torch.tensor([[50, 51], [52, 53], [54, 55]], device=device)
    final = [[*histories[i], answer] for i, answer in zip(order, answers.tolist(), strict=True)]
    target = _reference(eager, proc, final, device)
    geometry = QwenVLCacheGeometry.from_config(cfg)
    longest = max(cache.length for batch in gold.values() for _, cache in batch)
    active = geometry.payload_bytes(3, 3 * (longest + 5))
    branch = ids, mask, advanced, order, answers, target
    return model, rows, gold, active, branch


def _branch(engine, held, original, branch):
    """Check complete state after churn, pause, compaction, duplication and resume."""
    ids, mask, advanced, order, answers, target = branch
    errors = {"held": _check(held, original)}
    _, paused = engine.decode(held, ids, attention_mask=mask)
    errors["pause"] = _check(paused, advanced, mask)
    report = engine.plan_repack(paused, order)
    fork = engine.repack(paused, order, padding_side="right",
                         max_overlap_kv_bytes=report.minimum_overlap_kv_bytes)
    errors["fork"] = _check(fork, [advanced[i] for i in order])
    _, resumed = engine.decode(fork, answers)
    errors["resume"] = _check(resumed, target)
    errors["parent"] = _check(paused, advanced, mask)
    overlap = paused.kv_bytes + fork.kv_bytes + report.resident_bytes
    if overlap != report.minimum_overlap_kv_bytes:
        raise AssertionError("The compact copy did not meet its exact overlap limit")
    return {
        "errors": errors, "parent_bytes": paused.kv_bytes,
        "child_attention_bytes": fork.attention_bytes, "child_recurrent_bytes": fork.recurrent_bytes,
        "overlap_bytes": overlap, "visible": fork.visible_lengths.tolist(),
        "positions": fork.next_positions.tolist(), "resumed_positions": resumed.next_positions.tolist(),
    }


class _DecoderWork:
    """Observe real token dispatches on the first layer during the untimed audit."""

    def __init__(self):
        self.calls = []

    def observe(self, module, args):
        states = args[0]
        self.calls.append(states.size(0) * states.size(1))


def _turn(engine, store, prepared, target, tenant, seen, timed, *, copies=False, inspect_pages=None):
    """Read store counters outside the synchronized prefill interval."""
    before = store.hybrid_info()
    evicted = store.info().evictions
    with ExitStack() as stack:
        if not timed:
            trace = _DecoderWork()
            vision = _VisionWork(engine.model)
            layer = engine.model.model.language_model.layers[0]
            stack.enter_context(layer.register_forward_pre_hook(trace.observe))
            stack.enter_context(vision.module.register_forward_pre_hook(vision.observe))
        if timed:
            start, baseline = _start(engine.device, True)
        batch = engine.prefill_prepared(prepared, namespace=tenant)
        if timed:
            elapsed, peak = _reading(engine.device, start, baseline)

    errors = _check(batch, target)
    after = store.hybrid_info()
    live = store.info()
    features = store.feature_info()
    charges = {key: getattr(after, key) for key in _FIELDS}
    if sum(charges.values()) != live.tensor_bytes or live.tensor_bytes > live.max_bytes:
        raise AssertionError("Hybrid checkpoint tensor payload exceeds its measured limit")
    if after.recurrent_bytes != after.checkpoints * engine.bytes_per_row:
        raise AssertionError("Each physical checkpoint must own one complete recurrent state")
    if features.tensor_bytes > features.max_bytes:
        raise AssertionError("Feature store exceeded its budget")
    hits = sum(u.projected_hits for u in batch.prefix_usage)
    if tenant not in seen and (any(batch.matched_tokens) or hits):
        raise AssertionError("A tenant reused a private video or checkpoint from another tenant")
    seen.add(tenant)
    computed = sum(batch.plan.lengths) - sum(batch.matched_tokens)
    record = {
        "matched": batch.matched_tokens, "matched_groups": batch.matched_video_groups,
        "computed": computed, "replayed": after.replayed_tokens - before.replayed_tokens,
        "promotions": after.promotions - before.promotions,
        "decoder_calls": after.decoder_calls - before.decoder_calls,
        "evictions": live.evictions - evicted, "checkpoints": after.checkpoints,
        "projected_hits": hits, "projected_misses": sum(u.projected_misses for u in batch.prefix_usage),
        "feature_bytes": features.tensor_bytes, **charges,
    }
    if not 0 <= record["replayed"] <= computed:
        raise AssertionError("Replayed tokens are a subset of computed tokens")
    if copies:
        record.update({k: getattr(after, k) - getattr(before, k) for k in _COPY_FIELDS})
        # Conservation of live checkpoints independently gives the number
        # of publications, including leaves evicted later in the same batch.
        writes = after.checkpoints - before.checkpoints + record["evictions"]
        reads = sum(n > 0 for n in batch.matched_tokens)
        if (record["written_recurrent_bytes"] != writes * engine.bytes_per_row
                or record["restored_recurrent_bytes"] != reads * engine.bytes_per_row):
            raise AssertionError("Recurrent copy traffic disagrees with the observed cache mutations")
    if inspect_pages is not None:
        inspect_pages(store, before, after, record, timed)
    if timed:
        return batch, record, (elapsed, peak)
    if sum(trace.calls) != computed or len(trace.calls) != record["decoder_calls"]:
        raise AssertionError("Store counters disagree with actual decoder execution")
    record.update(errors=errors, call_lengths=trace.calls, vision_patches=vision.patches)
    return batch, record, None


def _replay(workload, options, checkpoint, policy, threshold, *, turns=_TURNS, copies=False,
            max_replay_tokens=None, inspect_pages=None, audit=None):
    """Construct independent stores for an untimed trace and each timed replay."""
    model, rows, gold, active, branch = workload
    tail = (dict(tail_threshold_tokens=threshold, next_prompt_tokens=_EXTRA) if policy == "tlru" else {})
    if checkpoint in _BOUNDED:
        tail["max_replay_tokens"] = max_replay_tokens
    store = MultimodalPrefixCache(model, hybrid_policy=checkpoint, eviction_policy=policy, **tail, **options)
    engine = QwenVLBatcher(model, prefix_cache=store, max_kv_bytes=active + options["max_bytes"])
    prepared = {key: engine.prepare(group, reserve_tokens=5) for key, group in rows.items()}
    seen = set()
    retained = None
    records, times, peaks = [], [], []
    for index, (tenant, name) in enumerate(turns):
        batch, record, measured = _turn(engine, store, prepared[name], gold[name], tenant, seen,
                                        timed=audit is not None, copies=copies, inspect_pages=inspect_pages)
        # The short companion has only one block, so all replay in this
        # workload belongs to the long row. A missing edge is a cold miss.
        if checkpoint == "bounded" and record["replayed"] > max_replay_tokens:
            raise AssertionError("Resident block replay exceeded the strict bound")
        if audit is None:
            records.append(record)
            if retained is None:
                retained = batch
        else:
            target = audit["turns"][index]
            if any(target[k] != value for k, value in record.items()):
                raise AssertionError("Timed replay performed different work from the audited pass")
            elapsed, peak = measured
            times.append(elapsed)
            if peak is not None:
                peaks.append(peak)
        del batch
    if audit is not None:
        return {"turn_ms": times, "total_ms": sum(times), "max_extra_peak_bytes": max(peaks, default=None)}

    summary = {key: sum(t[key] for t in records) for key in (
        "computed", "replayed", "promotions", "evictions", "decoder_calls", "vision_patches",
        "projected_hits", "projected_misses",
    )}
    if copies:
        summary.update({key: sum(turn[key] for turn in records) for key in _COPY_FIELDS})
        summary["max_replayed"] = max(turn["replayed"] for turn in records)
    summary["peak_resident_bytes"] = max(sum(turn[k] for k in _FIELDS) for turn in records)
    summary["peak_recurrent_bytes"] = max(t["recurrent_bytes"] for t in records)
    if inspect_pages is not None:
        # The privately issued first batch must remain valid with no
        # shared storage left, including all projections and page indices.
        store.clear()
        if store.info().tensor_bytes or store.hybrid_info().attention_pages:
            raise AssertionError("Clearing the store left resident page payloads")
    return {
        "checkpoint": checkpoint, "eviction": policy, "turns": records, "summary": summary,
        "branch": _branch(engine, retained, gold["original"], branch), "samples": [],
    }


@torch.no_grad()
def benchmark_hybrid_pressure(
    *, family="qwen3_5", device="cpu", length=64, seed=711, repeats=1,
    max_bytes=131072, max_feature_bytes=16384, max_prefill_tokens=64,
    eviction_policies=("lru",), threshold_tokens=32,
    checkpoint_policies=None, max_replay_tokens=None, edit_burst=False,
):
    """Compare checkpoint placement and eviction with one hybrid video workload.

    A single decoder byte cap includes K/V, normalized hidden vectors,
    convolution history and FP32 matrices. Projected features and live
    caller snapshots have independent allowances. The default eight turns
    include two cold namespaces. Set edit_burst to insert middle and tail
    edits, including a pair straddling a block boundary. A replay limit
    adds bounded and budgeted schedules. Select checkpoint_policies to
    benchmark only specific placements. Extended comparisons use v2 and
    include a separate one-row state copy probe.

    Estimated tail cost uses fused tokens. Actual elapsed time is measured
    with synchronized prefill calls, excluding the independent oracle,
    preparation, instrumentation, error checks and post-eviction branches.
    The eager oracle is quadratic. Use an isolated CUDA process and small
    input lengths before scaling a run.
    """
    device = _validate(family, device, length, max_bytes, max_feature_bytes, max_prefill_tokens, seed,
                       repeats, eviction_policies, threshold_tokens)
    if type(edit_burst) is not bool or (edit_burst and length < 4 * _BLOCK):
        raise ValueError("edit_burst must be boolean and requires at least 64 text tokens when enabled")
    if max_replay_tokens is not None and (type(max_replay_tokens) is not int or max_replay_tokens < 0):
        raise ValueError("max_replay_tokens must be a nonnegative integer or None")
    extended = edit_burst or max_replay_tokens is not None or checkpoint_policies is not None
    if checkpoint_policies is None:
        checkpoint_policies = _CHECKPOINTS + (_BOUNDED if max_replay_tokens is not None else ())
    if not isinstance(checkpoint_policies, (list, tuple)) or not checkpoint_policies or any(
        p not in _CHECKPOINTS + _BOUNDED for p in checkpoint_policies
    ) or len(set(checkpoint_policies)) != len(checkpoint_policies):
        raise ValueError("Select distinct checkpoint policies in a nonempty list")
    if any(p in _BOUNDED for p in checkpoint_policies) != (max_replay_tokens is not None):
        raise ValueError("Use max_replay_tokens together with bounded or budgeted policies")
    turns = edit_turns(_TURNS) if edit_burst else _TURNS
    offsets = burst_offsets(length, _BLOCK) if edit_burst else {}
    workload = _fixture(family, device, length, seed, offsets=offsets)
    replay_args = dict(turns=turns, copies=extended, max_replay_tokens=max_replay_tokens)
    model, _, gold, active, _ = workload
    options = {
        "max_bytes": max_bytes, "max_feature_bytes": max_feature_bytes, "max_prefill_tokens": max_prefill_tokens,
        "block_size": _BLOCK, "video_granularity": "group",
    }
    cases = {}
    for eviction in eviction_policies:  # Use a new store per placement.
        for checkpoint in checkpoint_policies:
            key = f"{eviction}_{checkpoint}"
            cases[key] = _replay(workload, options, checkpoint, eviction, threshold_tokens, **replay_args)

    # Rotate both the outer policy loop and the checkpoint order within
    # it. One full cycle balances each placement across execution slots.
    order = list(eviction_policies)
    layouts = list(checkpoint_policies)
    schedule = []
    for _ in range(repeats):
        run = []
        for policy in order:
            for placement in layouts:
                key = f"{policy}_{placement}"
                case = cases[key]
                trial = _replay(workload, options, placement, policy, threshold_tokens, audit=case, **replay_args)
                case["samples"].append(trial)
                run.append(key)
        schedule.append(run)
        order = order[1:] + order[:1]
        layouts = layouts[1:] + layouts[:1]
    for case in cases.values():
        case["median_ms"] = median(sample["total_ms"] for sample in case["samples"])
    extra = {}
    if extended:
        probe = measure_state_copies(gold["original"][0][1])
        if probe["bytes_per_copy"] != QwenVLCacheGeometry.from_config(model.config).bytes_per_row:
            raise AssertionError("The eager state has a different size from the decoder layout")
        extra = dict(copy_probe=probe, edit_offsets=offsets, max_replay_tokens=max_replay_tokens,
                     checkpoint_policies=list(checkpoint_policies))
    return {
        "schema": "coai.hybrid_pressure.v2" if extended else "coai.hybrid_pressure.v1",
        "synthetic": True, "family": family, **extra,
        "torch": str(torch.__version__), "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(model.embedding.weight.dtype), "seed": seed, "length": length,
        "repeats": repeats, "threshold_tokens": threshold_tokens, "next_prompt_tokens": _EXTRA,
        "geometry": asdict(QwenVLCacheGeometry.from_config(model.config)), "active_bytes": active,
        "turns": [{"namespace": ns, "variant": key, "lengths": [c.length for _, c in gold[key]]}
                  for ns, key in turns],
        "schedule": schedule, "atol": _TOL, "rtol": _TOL, "cases": cases, **options,
    }


def main(argv=None):
    """Create one offline comparison without replacing previous measurements."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="qwen3_5")
    parser.add_argument("--device", default="cpu")
    for name in ("length", "seed", "repeats", "max-bytes", "max-feature-bytes",
                 "max-prefill-tokens", "threshold-tokens", "max-replay-tokens"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--eviction-policies", choices=_EVICTIONS, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-policies", choices=_CHECKPOINTS + _BOUNDED, nargs="+",
                        default=argparse.SUPPRESS)
    parser.add_argument("--edit-burst", action="store_true")
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark_hybrid_pressure(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
