"""Replay timed media edits, prefix hits and text branches on native Qwen-VL.

Every measurement compares retained KV against independent eager forwards
from raw inputs. Preprocessing and prefix priming are outside the timer.
All requests stay in memory until the synchronized peak has been read.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import torch

from ..generation import MultimodalPrefixCache
from ..inference import QwenVLBatcher
from ..models import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from ..models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video as TimedClip
from ..models.vision_language.qwen3_vl import Video as StampedClip
from .paged_suffix import _reading, _start
from .retained import _TOL, _check, _error


_FAMILIES = ("qwen2_5_vl", "qwen3_vl")
_VARIANTS = ("original", "retime", "frame")
_RESERVE = 5
_NAMESPACE = "qwen-video-replay"


def _fixture(family, length, seed, device):
    """Interleave a long image/video request with short text, image and clip rows."""
    config = AutoConfig.for_model(family, attention_backend="sdpa")
    size = max(length + 256, config.text_config.max_position_embeddings)
    config = replace(config, text_config=replace(config.text_config, max_position_embeddings=size))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
        eager = AutoModelForImageTextToText.from_config(replace(config, attention_backend="eager")).eval()
        eager.load_state_dict(model.state_dict(), strict=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    def pixels(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32, device="cpu")

    tokens = torch.randint(32, 95, (length,), generator=generator, device="cpu").tolist()
    image, frames = pixels(3, 24, 40), pixels(5, 3, 16, 24)
    small = pixels(3, 3, 16, 16)
    timed = family == "qwen2_5_vl"
    processor = (Qwen2_5_VLProcessor if timed else Qwen3VLProcessor)(config)
    short_clip = TimedClip(small, 1.) if timed else StampedClip(small, [[9], [10]])
    shorter = [
        [[0, 2, 3]],
        # Give this lane a distinct leading token. At 1024 text tokens a
        # shared 1/8 slice would accidentally prime a complete 128-token
        # block for the long request in the very same cold prefill.
        [[20, *tokens[1:max(1, length // 8)]], pixels(3, 16, 16), [18]],
        [[4], short_clip, [19]],
    ]
    requests = {}
    for variant in _VARIANTS:
        clip = frames.clone()
        if variant == "frame":
            clip[2].neg_()
        if timed:
            video = TimedClip(clip, 1. if variant == "retime" else 2.)
        else:
            stamps = [[9, 7], [10, 12, 13] if variant == "retime" else [10], [11, 8]]
            video = StampedClip(clip, stamps)
        requests[variant] = [[tokens, image, [13, 14], video, [15, 16]], *shorter]
    return (model.to(device=device, dtype=torch.float32), eager.to(device=device, dtype=torch.float32),
            processor, requests)


def _reference(eager, processor, rows, device):
    """Render singleton prompts independently of the grouped host packer."""
    return [eager.prefill(**processor([row], device=device)) for row in rows]


def _work(batch):
    return {
        "matched_tokens": batch.matched_tokens, "matched_video_groups": batch.matched_video_groups,
        "computed_tokens": sum(batch.plan.lengths) - sum(batch.matched_tokens),
        "projected_hits": sum(u.projected_hits for u in batch.prefix_usage),
        "projected_misses": sum(u.projected_misses for u in batch.prefix_usage),
    }


def _verify_reuse(family, variant, batch):
    """A changed timestamp invalidates context while keeping projected pixels."""
    work = _work(batch)
    hits = work["matched_tokens"]
    if hits[1:] != batch.plan.lengths[1:]:
        raise AssertionError("Unchanged neighboring requests lost prefix reuse")
    if variant == "original":
        if hits != batch.plan.lengths or work["projected_hits"] or work["projected_misses"]:
            raise AssertionError("Expected a complete hit with no vision work")
    else:
        if not 0 < hits[0] < batch.plan.lengths[0]:
            raise AssertionError("An edit must preserve only the preceding context")
        if work["projected_misses"] != int(variant == "frame"):
            raise AssertionError("Only one replacement temporal group needs a new projection")
        if family == "qwen3_vl" and work["matched_video_groups"][0] != 1:
            raise AssertionError("Expected exactly the first temporal group to remain reusable")
        if variant == "retime" and work["projected_hits"] == 0:
            raise AssertionError("Retimed pixels must reuse the vision projection")
    return work


def _trace(engine, parent, rows, gold, eager, processor):
    """Pause one lane and compare forked answers against new raw-pixel forwards."""
    device = engine.device
    ids = torch.arange(36, 48, device=device).view(4, 3)
    mask = torch.tensor([[1, 0, 1], [0, 0, 0], [0, 1, 1], [1, 1, 0]], device=device, dtype=torch.bool)
    scores, decoded = engine.decode(parent, ids, attention_mask=mask)
    histories = []
    error = 0.
    for i, row in enumerate(rows):
        text = ids[i, mask[i]].tolist()
        histories.append([*row, text] if text else row)
        if text:
            expected, _ = eager.decode(ids[i, mask[i]][None], gold[i][1])
            error = max(error, _error(scores[i, mask[i]], expected[0]))
    advanced = _reference(eager, processor, histories, device)
    checks = {"decode": _check(decoded, advanced, mask)}
    checks["decode"]["logits"] = max(checks["decode"]["logits"], error)
    order = (1, 0, 0, 2)
    report = engine.plan_repack(decoded, order)
    branch = engine.repack(decoded, order, padding_side="right",
                           max_overlap_kv_bytes=report.minimum_overlap_kv_bytes)
    checks["fork"] = _check(branch, [advanced[i] for i in order])
    if report.resident_bytes + decoded.kv_bytes + branch.kv_bytes != report.minimum_overlap_kv_bytes:
        raise AssertionError("The branch must fit the zero-padding overlap limit")

    tail = torch.arange(52, 60, device=device).view(4, 2)
    axes = []
    with engine.model.model.language_model.register_forward_pre_hook(
        lambda module, args: axes.append(args[1].clone())
    ):
        actual, resumed = engine.decode(branch, tail)
    final = []
    error = 0.
    for group, positions in zip(branch.plan.groups, axes, strict=True):
        for lane, dest in enumerate(group.rows):
            texts = [*histories[order[dest]], tail[dest].tolist()]
            reference = eager.model.inspect(**processor([texts], device=device), use_cache=True)
            logits = eager.lm_head(reference.last_hidden_state[:, -2:])
            torch.testing.assert_close(positions[:, lane], reference.position_ids[:, 0, -2:])
            error = max(error, _error(actual[dest], logits[0]))
            final.append((dest, (logits[:, -1], reference.past_key_values)))
    checks["resume"] = _check(resumed, [item for _, item in sorted(final)])
    checks["resume"]["logits"] = max(checks["resume"]["logits"], error)
    checks["source"] = _check(decoded, advanced, mask)
    return {
        "order": order, "visible_after_pause": decoded.visible_lengths.tolist(),
        "cursor_after_pause": decoded.next_positions.tolist(), "cursor_after_resume": resumed.next_positions.tolist(),
        "parent_kv_bytes": decoded.kv_bytes, "child_kv_bytes": branch.kv_bytes,
        "resident_bytes": report.resident_bytes, "overlap_kv_bytes": report.minimum_overlap_kv_bytes,
        "errors": checks,
    }


def _validate(family, device, length, seed, repeats):
    if family not in _FAMILIES:
        raise ValueError("Choose qwen2_5_vl or qwen3_vl")
    if any(type(n) is not int or n < 1 for n in (length, repeats)):
        raise ValueError("length and repeats must be positive integers")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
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


@torch.no_grad()
def benchmark_qwen_batches(*, family="qwen3_vl", device="cpu", length=64, seed=711, repeats=6):
    """Compare direct and prefix-assisted prefill after isolated video edits.

    Each measurement starts with an identical resident original, including
    the direct path which bypasses it. This controls for live allocations.
    Raw host input assembly, priming, checking and branch tracing are
    outside the measured region. Device transfer, lookup, any uncached
    vision work and the retained decoder output are inside it.

    The eager oracle uses full unpadded histories and quadratic attention.
    Start small on memory-constrained devices. Run in an isolated process
    because the CUDA allocator's peak statistic is device-wide.
    """
    device = _validate(family, device, length, seed, repeats)
    model, eager, processor, requests = _fixture(family, length, seed, device)
    gold = {key: _reference(eager, processor, rows, device) for key, rows in requests.items()}
    caches = [cache for targets in gold.values() for _, cache in targets]
    unit = sum(c.kv.nbytes for c in caches) // sum(c.length for c in caches)
    capacity = unit * len(gold["original"]) * (max(c.length for c in caches) + _RESERVE)
    resident = max(1 << 20, 4 * capacity)
    granularity = "group" if family == "qwen3_vl" else "clip"
    store = MultimodalPrefixCache(
        model, max_bytes=resident, max_feature_bytes=resident, block_size=128,
        coalesce_kv=True, video_granularity=granularity,
    )
    direct = QwenVLBatcher(model, max_batch_size=2, max_kv_bytes=capacity)
    reuse = QwenVLBatcher(model, max_batch_size=2, max_kv_bytes=capacity + resident, prefix_cache=store)
    raw = {k: direct.prepare(rows, reserve_tokens=_RESERVE) for k, rows in requests.items()}
    shared = {k: reuse.prepare(rows, reserve_tokens=_RESERVE) for k, rows in requests.items()}

    def prime():
        # Do not let a measured edit become a complete hit on the next trial.
        store.clear()
        original = reuse.prefill_prepared(shared["original"], namespace=_NAMESPACE)
        if any(original.matched_tokens):
            raise AssertionError("Expected an empty store before priming")

    audits = {}
    measurements = {}
    cases = {}
    for key, rows in requests.items():
        if raw[key].plan != shared[key].plan:
            raise AssertionError("Direct and cached cases must use the same active budget")
        projected = direct.prepare(rows, reserve_tokens=_RESERVE, padding_side="right", project=True)
        projected_errors = _check(direct.prefill_prepared(projected), gold[key])
        del projected
        _check(direct.prefill_prepared(raw[key]), gold[key])
        prime()
        batch = reuse.prefill_prepared(shared[key], namespace=_NAMESPACE)
        audits[key] = {
            "lengths": batch.plan.lengths, "positions": batch.next_positions.tolist(),
            "kv_bytes": batch.kv_bytes, "reserved_kv_bytes": batch.plan.reserved_kv_bytes,
            "groups": [{"rows": g.rows, "width": g.width} for g in batch.plan.groups],
            "usage": _verify_reuse(family, key, batch), "projected_errors": projected_errors,
            "errors": _check(batch, gold[key]),
            "trace": _trace(reuse, batch, rows, gold[key], eager, processor),
        }
        del batch
        _verify_reuse(family, "original", reuse.prefill_prepared(shared["original"], namespace=_NAMESPACE))
        for mode in ("direct", "reuse"):
            name = f"{mode}_{key}"
            cases[name] = (mode, key)
            measurements[name] = {"samples": []}

    def sample(mode, key):
        prime()
        start, base = _start(device, True)
        if mode == "reuse":
            output = reuse.prefill_prepared(shared[key], namespace=_NAMESPACE)
        else:
            output = direct.prefill_prepared(raw[key])
        elapsed, peak = _reading(device, start, base)
        if mode == "reuse" and _verify_reuse(family, key, output) != audits[key]["usage"]:
            raise AssertionError("Timed replay performed different work from the audited replay")
        return {"ms": elapsed, "baseline_bytes": base, "extra_peak_bytes": peak,
                "errors": _check(output, gold[key])}

    order = list(cases)
    schedule = []
    for _ in range(repeats):
        schedule.append(order)
        for name in order:
            measurements[name]["samples"].append(sample(*cases[name]))
        order = order[1:] + order[:1]
    for entry in measurements.values():
        samples = entry["samples"]
        entry["median_ms"] = median(s["ms"] for s in samples)
        entry["extra_peak_bytes"] = (max(s["extra_peak_bytes"] for s in samples)
                                     if device.type == "cuda" else None)
    return {
        "schema": "coai.qwen_batches.v1", "family": family, "synthetic": True, "seed": seed,
        "torch": str(torch.__version__), "device": str(device), "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(next(model.parameters()).dtype), "length": length, "padding_side": "left",
        "active_kv_bytes": capacity, "prefix_kv_limit": resident, "feature_limit": resident,
        "video_granularity": granularity, "bytes_per_token": unit, "reserve_tokens": _RESERVE,
        "atol": _TOL, "rtol": _TOL, "repeats": repeats, "schedule": schedule,
        "variants": audits, "measurements": measurements,
    }


def main(argv=None):
    """Create a machine-readable report without replacing an existing capture."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=_FAMILIES, default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    for name in ("length", "seed", "repeats"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark_qwen_batches(**options), indent=2, allow_nan=False)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
