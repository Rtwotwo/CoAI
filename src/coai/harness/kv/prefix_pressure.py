"""Replay the same interleaved video sessions at bounded cache capacities.

The cache starts empty for every policy and every replay. A trace contains
a repeated answer, an edited frame, a competing prefix and a user who
submits identical content under a separate namespace. Oracle forwards
use raw media and preserve neither a previous cache nor its projections.

https://arxiv.org/abs/2312.07104
https://arxiv.org/abs/2510.15152
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/evict_policy.py
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median

import torch

from ...generation import MultimodalPrefixCache
from ...inference import LlavaBatcher, QwenVLBatcher
from ..vlm.llava_batches import _fixture as _llava
from .paged_suffix import _reading, _start
from ..vlm.qwen_batches import _fixture as _qwen
from ..vlm.qwen_batches import _reference
from .retained import _TOL, _check


_FAMILIES = ("llava_next_video", "qwen2_5_vl", "qwen3_vl")
_POLICIES = ("lru", "fifo", "lfu", "tlru")
_TURNS = (
    ("a", "original"), ("a", "original"), ("b", "original"), ("a", "extend"),
    ("a", "frame"), ("a", "original"), ("c", "question"), ("a", "question"),
    ("b", "frame"), ("a", "original"), ("b", "original"), ("a", "extend"),
)
_EXTENSION = 8
_BLOCK = 16


def _validate(family, device, length, seed, repeats, budgets, features, namespace, threshold):
    if family not in _FAMILIES:
        raise ValueError("Choose a supported video family")
    if type(length) is not int or length < _BLOCK or type(repeats) is not int or repeats < 1:
        raise ValueError("Use at least 16 leading text tokens and one replay")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    if not isinstance(budgets, (list, tuple)) or not budgets or any(
        type(b) is not int or b <= 0 for b in budgets
    ) or len(set(budgets)) != len(budgets):
        raise ValueError("budget_percent must contain distinct positive integers")
    if type(features) is not int or features < 0:
        raise ValueError("feature_percent must be a nonnegative integer")
    if type(namespace) is not int or not 0 <= namespace <= 100:
        raise ValueError("namespace_percent must be an integer between zero and 100")
    if type(threshold) is not int or threshold < 0:
        raise ValueError("threshold_tokens must be a nonnegative integer")
    try:
        target = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if target.type == "cpu":
        return torch.device("cpu")
    if target.type != "cuda" or not torch.cuda.is_available() or (
        target.index is not None and target.index >= torch.cuda.device_count()
    ):
        raise ValueError("Select CPU or available CUDA")
    return target


def _workload(family, length, seed, device):
    """Share existing native fixtures and edit one variable per request."""
    if family == "llava_next_video":
        models, processor, rows, edited, _ = _llava(family, length, 16, 2, seed, 16, device)
        model, oracle, original = models["sdpa"], models["reference"], rows[0]
        batcher = LlavaBatcher
    else:
        model, oracle, processor, requests = _qwen(family, length, seed, device)
        original, edited = requests["original"][0], requests["frame"][0]
        batcher = QwenVLBatcher

    # Use the same text-only neighbor and force a first-token miss for
    # the edited question. Its pixels can still reuse prior projections.
    variants = {
        "original": original,
        "extend": [*original, list(range(60, 60 + _EXTENSION))],
        "frame": edited,
        "question": [[20, *original[0][1:]], *original[1:]],
    }
    rows = {name: [row, [[0, 2, 3]]] for name, row in variants.items()}
    gold = {name: _reference(oracle, processor, group, device) for name, group in rows.items()}
    order = (1, 0, 0)
    answers = torch.tensor([[42, 43], [44, 45], [46, 47]], device=device)
    final = [[*rows["original"][i], tail] for i, tail in zip(order, answers.tolist(), strict=True)]
    branch = _reference(oracle, processor, final, device)
    unit = gold["original"][0][1].kv.nbytes // gold["original"][0][1].length
    longest = max(cache.length for group in gold.values() for _, cache in group)
    active = len(order) * (longest + answers.size(1)) * unit
    return model, batcher, rows, gold, active, (order, answers, branch)


def _calibrate(batcher, model, original, active, options):
    """Measure exact logical charges, including normalized boundary summaries."""
    # Decoder snapshots are bounded by active. Features have unrelated
    # shapes and dtypes. These are lazy limits, not eager allocations.
    probe = MultimodalPrefixCache(model, max_bytes=1 << 50, max_feature_bytes=1 << 50, **options)
    engine = batcher(model, prefix_cache=probe, max_kv_bytes=probe.info().max_bytes + active)
    engine.prefill(original, namespace="calibration", policy="individual")
    kv, features = probe.info(), probe.feature_info()
    if not kv.tensor_bytes or not features.tensor_bytes or kv.evictions or features.evictions or features.bypasses:
        raise AssertionError("Calibration requires a fully resident multimodal prompt")
    return kv.tensor_bytes, features.tensor_bytes


def _residency(store, tenants, local):
    """Check conservation across tenant ledgers after each mixed batch."""
    cache, features = store.info(), store.feature_info()
    allocations = [store.namespace_info(name) for name in tenants]
    if sum(item.kv_bytes for item in allocations) != cache.tensor_bytes:
        raise AssertionError("Decoder namespace charges do not sum to resident bytes")
    if sum(item.feature_bytes for item in allocations) != features.tensor_bytes:
        raise AssertionError("Feature namespace charges do not sum to resident bytes")
    if cache.tensor_bytes > cache.max_bytes or features.tensor_bytes > features.max_bytes:
        raise AssertionError("Resident bytes exceeded a global ceiling")
    if any(item.kv_bytes > local for item in allocations):
        raise AssertionError("A tenant exceeded the decoder namespace ceiling")
    return {
        "kv_bytes": cache.tensor_bytes, "feature_bytes": features.tensor_bytes,
        "kv_evictions": cache.evictions, "feature_evictions": features.evictions,
    }


def _audit_branch(engine, held, gold, continuation):
    """An already issued answer state remains usable after cache churn."""
    source = _check(held, gold)
    order, answers, target = continuation
    budget = engine.plan_repack(held, order)
    fork = engine.repack(held, order, max_overlap_kv_bytes=budget.minimum_overlap_kv_bytes)
    errors = _check(fork, [gold[i] for i in order])
    _, resumed = engine.decode(fork, answers)
    return {"source": source, "fork": errors, "resume": _check(resumed, target)}


def _summary(turns, threshold):
    """Compute per-row excess without averaging away an expensive video row."""
    work = [n - h for turn in turns for n, h in zip(turn["lengths"], turn["matched"], strict=True)]
    return {
        "tokens": sum(sum(t["lengths"]) for t in turns),
        "computed_tokens": sum(work),
        "max_uncached_tokens": max(work),
        "excess_tokens": sum(max(0, n - threshold) for n in work),
        "rows_over_threshold": sum(n > threshold for n in work),
        "vision_patches": sum(t["vision_patches"] for t in turns),
        "vision_calls": sum(t["vision_calls"] for t in turns),
        "projected_hits": sum(t["projected_hits"] for t in turns),
        "projected_misses": sum(t["projected_misses"] for t in turns),
        "kv_evictions": sum(t["kv_evictions"] for t in turns),
        "feature_evictions": sum(t["feature_evictions"] for t in turns),
    }


class _VisionWork:
    """Count actual pre-merge patches independently of cache lookup counters.

    LLaVA invokes CLIP on square image tiles and decoded video frames.
    Qwen supplies an already packed matrix of spatiotemporal patches.
    Only the untimed audit installs this observer. A disabled feature store
    records no feature misses but can still run the entire vision encoder.
    """

    def __init__(self, model):
        self.patches = 0
        self.calls = 0
        if model.config.model_type == "llava_next_video":
            self.module = model.model.vision_tower
            self.patch_size = model.config.vision_config.patch_size
        else:
            self.module = model.model.visual
            self.patch_size = None

    def observe(self, module, args):
        pixels = args[0]
        self.calls += 1
        if self.patch_size is None:
            if pixels.ndim != 2:
                raise AssertionError("Expected packed Qwen patch rows")
            self.patches += pixels.size(0)
        else:
            if pixels.ndim != 4:
                raise AssertionError("Expected a batch of CLIP images")
            height, width = pixels.shape[-2:]
            self.patches += pixels.size(0) * (height // self.patch_size) * (width // self.patch_size)


def _replay(policy, limits, workload, options, threshold, *, timed):
    """Use a new empty store, fresh counters and an identical turn order."""
    model, batcher, rows, gold, active, continuation = workload
    tail = (dict(tail_threshold_tokens=threshold, next_prompt_tokens=_EXTENSION)
            if policy == "tlru" else {})
    store = MultimodalPrefixCache(model, **limits, **options, eviction_policy=policy, **tail)
    engine = batcher(model, prefix_cache=store, max_kv_bytes=active + limits["max_bytes"])
    device = engine.device
    # Grouping is identical for the four policies. One row per rectangle
    # also prevents another lane from changing the visible key count.
    prepared = {name: engine.prepare(group, policy="individual", reserve_tokens=2)
                for name, group in rows.items()}
    held = None
    tenants = set()
    turns, times, peaks = [], [], []
    totals = {"kv_evictions": 0, "feature_evictions": 0}
    for tenant, variant in _TURNS:
        work = _VisionWork(model)
        hook = nullcontext() if timed else work.module.register_forward_pre_hook(work.observe)
        with hook:
            start, baseline = _start(device, True) if timed else (None, None)
            batch = engine.prefill_prepared(prepared[variant], namespace=tenant)
        if timed:
            elapsed, peak = _reading(device, start, baseline)
            times.append(elapsed)
            if peak is not None:
                peaks.append(peak)
        errors = _check(batch, gold[variant])
        hits = sum(item.projected_hits for item in batch.prefix_usage)
        if tenant not in tenants and (any(batch.matched_tokens) or hits):
            raise AssertionError("A new namespace reused an existing tenant's content")
        tenants.add(tenant)
        state = _residency(store, tenants, limits["max_namespace_bytes"])
        # Counters are cumulative for the store. Log per-turn deltas to
        # distinguish a cold bypass from repeated evictions on a hot path.
        for field, before in totals.items():
            totals[field] = state[field]
            state[field] -= before
        turns.append({
            "tenant": tenant, "variant": variant, "lengths": batch.plan.lengths,
            "matched": batch.matched_tokens, "projected_hits": hits,
            "projected_misses": sum(item.projected_misses for item in batch.prefix_usage),
            **state, "errors": errors,
        })
        if not timed:
            if (held is None and not work.patches) or (all(
                n == h for n, h in zip(batch.plan.lengths, batch.matched_tokens, strict=True)
            ) and work.patches):
                raise AssertionError("Cold or fully matched trace performed unexpected vision work")
            turns[-1].update(vision_patches=work.patches, vision_calls=work.calls)
        if held is None and not timed:
            held = batch
        del batch

    if not timed:
        return {
            "turns": turns, "summary": _summary(turns, threshold),
            "branch": _audit_branch(engine, held, gold["original"], continuation),
        }
    return turns, {"turn_ms": times, "total_ms": sum(times), "max_extra_peak_bytes": max(peaks, default=None)}


@torch.no_grad()
def benchmark_prefix_pressure(
    *, family="llava_next_video", device="cpu", length=80, seed=711, repeats=1,
    budget_percent=(75, 150, 250), feature_percent=100, namespace_percent=100, threshold_tokens=48,
):
    """Compare LRU, FIFO, LFU and T-LRU on one video workload.

    A budget of 100 percent holds exactly one original video request and
    its text neighbor. The feature limit scales independently. A namespace
    receives at most namespace_percent of the global decoder cache. This
    parameter does not partition visual features. Active answer snapshots
    are accounted separately.

    Each case first runs a correctness and ownership audit. Timed trials
    then rotate policy order, synchronizing every prefill. Timing excludes
    host preparation, reference execution, validation and branch decoding.
    excess_tokens is a proxy for the tail, not a latency prediction.
    """
    target = _validate(family, device, length, seed, repeats, budget_percent,
                       feature_percent, namespace_percent, threshold_tokens)
    workload = _workload(family, length, seed, target)
    model, batcher, rows, _, active, _ = workload
    options = {
        "block_size": _BLOCK, "coalesce_kv": True,
        "video_granularity": "clip" if family == "qwen2_5_vl" else "group",
    }
    kv, features = _calibrate(batcher, model, rows["original"], active, options)
    offsets = (i % len(_POLICIES) for i in range(repeats))
    schedule = [list(_POLICIES[i:] + _POLICIES[:i]) for i in offsets]
    budgets = []
    for percent in budget_percent:
        capacity = max(1, kv * percent // 100)
        limits = dict(max_bytes=capacity, max_namespace_bytes=capacity * namespace_percent // 100,
                      max_feature_bytes=features * feature_percent // 100)
        cases = {}
        for policy in _POLICIES:
            audit = _replay(policy, limits, workload, options, threshold_tokens, timed=False)
            cases[policy] = {**audit, "samples": []}

        for order in schedule:
            for policy in order:
                turns, sample = _replay(policy, limits, workload, options, threshold_tokens, timed=True)
                expected = cases[policy]["turns"]
                for measured, reference in zip(turns, expected, strict=True):
                    if any(measured[k] != reference[k] for k in measured if k != "errors"):
                        raise AssertionError("Timed trace diverged from the audited work")
                cases[policy]["samples"].append(sample)
        for case in cases.values():
            case["median_ms"] = median(s["total_ms"] for s in case["samples"])
        budgets.append({"percent": percent, **limits, "policies": cases})

    return {
        "schema": "coai.prefix_pressure.v1", "synthetic": True, "family": family, "device": str(target),
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        "dtype": str(next(model.parameters()).dtype), "seed": seed, "length": length, "repeats": repeats,
        "model_kv_bytes": kv, "model_feature_bytes": features, "active_bytes": active,
        "threshold_tokens": threshold_tokens, "next_prompt_tokens": _EXTENSION, **options,
        "namespace_percent": namespace_percent, "feature_percent": feature_percent,
        "atol": _TOL, "rtol": _TOL, "schedule": schedule, "budgets": budgets,
    }


def main(argv=None):
    """Write the audited trace to stdout and optionally to a new JSON file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=_FAMILIES, default="llava_next_video")
    parser.add_argument("--device", default="cpu")
    for name in ("length", "seed", "repeats", "feature-percent", "namespace-percent", "threshold-tokens"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--budget-percent", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark_prefix_pressure(**options), allow_nan=False, indent=2)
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
