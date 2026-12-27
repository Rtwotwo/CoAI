"""Compare persistent singletons, length buckets and padded LLaVA batches.

All policies share the same total KV ceiling and reserve room for a text
continuation. Timings start with already projected media and end with all
rectangles live. Independent raw-pixel forwards supply the reference even
on a full cache hit. No external model files or network access are needed.

https://huggingface.co/docs/transformers/en/main_classes/pipelines#pipeline-batching
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import torch

from ..generation import MultimodalPrefixCache
from ..inference import LlavaBatcher
from ..models import AutoConfig, AutoModelForImageTextToText, LlavaProcessor, LlavaNextProcessor, LlavaNextVideoProcessor
from .paged_suffix import _reading, _start


_PROCESSORS = {"llava": LlavaProcessor, "llava_next": LlavaNextProcessor,
               "llava_next_video": LlavaNextVideoProcessor}
_POLICIES = {"padded": 4, "bucket": 2, "individual": 1}
_TOL = 3e-5


def _fixture(family, length, side, steps, seed, chunk, device):
    """Render singletons independently to determine exact marker-expanded lengths."""
    config = AutoConfig.for_model(family)
    vision = replace(config.vision_config, image_size=side, patch_size=4)
    grid = {} if family == "llava" else {"image_grid_pinpoints": None}
    config = replace(config, vision_config=vision, **grid)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    text = torch.randint(24, 96, (length,), generator=rng, device="cpu").tolist() + [24]

    def pixels(*shape):
        return torch.rand(*shape, device="cpu", dtype=torch.float32, generator=rng)

    if family == "llava":
        first, second = pixels(3, side, side), pixels(3, side, side)
    else:
        first = pixels(3, side, 2 * side)
        second = (pixels(6, 3, side, side) if family == "llava_next_video"
                  else pixels(3, 2 * side, 2 * side))
    shorter = second[:2] if family == "llava_next_video" else second
    # Deliberately interleave sizes. Reordering only the results without
    # also reordering media and visibility would corrupt the first row.
    rows = [
        [text, first, [40], second, [41]],
        [text[:max(1, length // 16)]],
        [text[:length // 2], shorter, [41]],
        [text[:max(1, length // 8)], first, [41]],
    ]
    edited = list(rows[0])
    edited[3] = second.clone()
    if family == "llava_next_video":
        edited[3][2].neg_()
    else:
        edited[3][:, :side // 2, :side // 2].add_(1.)
    processor = _PROCESSORS[family](config)
    lengths = [processor([row])["input_ids"].size(1) for row in rows]
    if chunk >= max(lengths):
        raise ValueError("Choose a query chunk size smaller than the longest fused prompt")
    context = max(config.text_config.max_position_embeddings, max(lengths) + steps + 1)
    config = replace(config, text_config=replace(config.text_config, max_position_embeddings=context))
    processor = _PROCESSORS[family](config)
    models = {}
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        for name, backend, size in (("reference", "eager", None), ("sdpa", "sdpa", None), ("tiled", "sdpa", chunk)):
            cfg = replace(config, attention_backend=backend, text_query_chunk_size=size)
            model = AutoModelForImageTextToText.from_config(cfg).eval().to(device=device, dtype=torch.float32)
            if models:
                model.load_state_dict(models["reference"].state_dict(), strict=True)
            models[name] = model
    return models, processor, rows, edited, lengths


def _error(actual, target):
    torch.testing.assert_close(actual, target, atol=_TOL, rtol=_TOL)
    return float((actual - target).abs().max())


def _check(batch, gold, suffix_mask=None):
    """Match all visible K and V at their chronological indices, including after compaction."""
    kv_error = logit_error = 0.
    visited = []
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        for lane, row in enumerate(group.rows):
            logits, reference = gold[row]
            mask = cache.key_mask[lane]
            length = batch.plan.lengths[row]
            start = group.width - length if batch.padding_side == "left" else 0
            expected_mask = mask.new_zeros(group.width + batch.appended)
            expected_mask[start:start + length] = True
            if batch.appended:
                expected_mask[group.width:] = True if suffix_mask is None else suffix_mask[row]
            torch.testing.assert_close(mask, expected_mask)
            if int(mask.sum()) != reference.length:
                raise AssertionError("Visible history has an unexpected length")
            torch.testing.assert_close(cache.next_position[lane], reference.next_position[0])
            logit_error = max(logit_error, _error(batch.logits[row], logits[0]))
            for planes, expected in zip(cache.kv.layers, reference.kv.layers, strict=True):
                for name in ("key", "value"):
                    delta = _error(planes[name][lane, :, mask], expected[name][0])
                    kv_error = max(kv_error, delta)
            visited.append(row)
    if sorted(visited) != list(range(len(gold))):
        raise AssertionError("Every request must be delivered exactly once")
    return {"kv": kv_error, "logits": logit_error}


def _continuation(model, gold, steps, device):
    """Create a shared reference with an interior hole and a fully paused row."""
    ids = torch.arange(steps * len(gold), device=device).view(len(gold), steps) % 64 + 5
    visible = torch.ones_like(ids, dtype=torch.bool)
    visible[0, 1] = False
    visible[1] = False
    visible[2, -1] = False
    final = ids[:, :1] + 1
    history, outputs, continued = [], [], []
    for row, (logits, state) in enumerate(gold):
        tokens = ids[row, visible[row]]
        scores = None
        if len(tokens):
            scores, state = model.decode(tokens[None], state)
            logits = scores[:, -1]
        outputs.append(scores)
        history.append((logits, state))
        after, cache = model.decode(final[row:row+1], state)
        continued.append((after[:, -1], cache))
    return ids, visible, history, outputs, final, continued


def _validate_case(engine, batch, gold, continuation):
    ids, visible, history, outputs, final, continued = continuation
    errors = {"prefill": _check(batch, gold)}
    results, advanced = engine.decode(batch, ids, attention_mask=visible)
    errors["decode"] = _check(advanced, history, visible)
    for i, scores in enumerate(outputs):
        if scores is not None:
            delta = _error(results[i, visible[i]], scores[0])
            errors["decode"]["logits"] = max(delta, errors["decode"]["logits"])
    # Compact to singletons to make the recoverable padding cost explicit.
    compact = engine.repack(advanced, policy="individual", reserve_tokens=1)
    errors["repack"] = _check(compact, history)
    _, after = engine.decode(compact, final)
    errors["resume"] = _check(after, continued)
    return {"errors": errors, "decoded_bytes": advanced.kv_bytes,
            "compacted_bytes": compact.kv_bytes, "resumed_bytes": after.kv_bytes}


def _cache_replay(model, oracle, processor, rows, edit, gold, capacity, device):
    """Replay an edited second image or video without serving stale suffixes."""
    family = model.config.model_type
    auxiliary = {}
    if family == "llava_next":
        auxiliary = {"max_tile_bytes": capacity, "max_tiles_per_call": 2}
    if family == "llava_next_video":
        auxiliary = {"video_granularity": "group"}
    # Prefix summaries also cost memory. Keep sufficient residency for
    # both branches. This auxiliary replay is outside the timed trials.
    resident = 4 * capacity
    store = MultimodalPrefixCache(model, max_bytes=resident, block_size=32, coalesce_kv=True,
                                  max_feature_bytes=resident, **auxiliary)
    engine = LlavaBatcher(model, max_batch_size=2, max_kv_bytes=capacity + resident, prefix_cache=store)
    cold = engine.prefill(rows, namespace="trace")
    changed = engine.prefill([edit, *rows[1:]], namespace="trace", padding_side="left")
    restored = engine.prefill(rows, namespace="trace")
    replacement = oracle.prefill(**processor([edit], device=device))
    errors = {"cold": _check(cold, gold), "changed": _check(changed, [replacement, *gold[1:]]),
              "restored": _check(restored, gold)}
    hits = changed.matched_tokens
    if (not 0 < hits[0] < cold.plan.lengths[0] or hits[1:] != cold.plan.lengths[1:]
            or restored.matched_tokens != cold.plan.lengths):
        raise AssertionError("The edited path and the original path must remain distinct")
    usage = changed.prefix_usage
    work = {name: sum(getattr(u, name) for u in usage)
            for name in ("projected_misses", "projected_hits", "tile_hits", "tile_misses")}
    if family == "llava_next_video" and (work["projected_misses"], work["projected_hits"]) != (1, 3):
        raise AssertionError("Only the replacement frame should require a new projection")
    if family == "llava_next" and (work["tile_hits"], work["tile_misses"]) != (3, 2):
        raise AssertionError("Expected only the overview and one detail tile to change")
    return {"edit": "frame" if family == "llava_next_video" else "corner", "errors": errors,
            "changed_hits": hits, "restored_hits": restored.matched_tokens, "work": work}


def _validate_workload(family, device, length, tile_size, steps, query_chunk_size, seed, repeats):
    """Keep the prefill and migration fixtures on the same validated device."""
    if family not in _PROCESSORS:
        raise ValueError("Choose llava, llava_next or llava_next_video")
    if type(length) is not int or length < 2 or type(steps) is not int or steps < 3:
        raise ValueError("Use at least two leading tokens and three suffix steps")
    if type(tile_size) is not int or tile_size < 8 or tile_size % 8:
        raise ValueError("tile_size must be a positive multiple of eight")
    if any(type(v) is not int or v < 1 for v in (query_chunk_size, repeats)):
        raise ValueError("query_chunk_size and repeats must be positive integers")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    try:
        device = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if device.type != "cpu" and (device.type != "cuda" or not torch.cuda.is_available()
                                 or device.index is not None and device.index >= torch.cuda.device_count()):
        raise ValueError("Select CPU or available CUDA")
    return device


@torch.no_grad()
def benchmark_llava_batches(
    *, family="llava_next", device="cpu", length=64, tile_size=16, steps=5,
    query_chunk_size=16, seed=314, repeats=6,
):
    """Measure all-live prompt prefill at one total KV capacity.

    length counts the leading text tokens. tile_size is the CLIP side in
    pixels. Each group reserves steps positions per row. Wall times exclude
    processor, projection, reference checks and subsequent text decoding.
    Compare policies within one capture, with a dedicated CUDA process.
    """
    device = _validate_workload(family, device, length, tile_size, steps, query_chunk_size, seed, repeats)
    models, processor, rows, edit, lengths = _fixture(family, length, tile_size, steps, seed, query_chunk_size, device)
    oracle = models["reference"]
    gold = [oracle.prefill(**processor([row], device=device)) for row in rows]
    continuation = _continuation(oracle, gold, steps, device)
    unit = sum(state.kv.nbytes for _, state in gold) // sum(lengths)
    capacity = unit * len(rows) * (max(lengths) + steps)
    replay = _cache_replay(models["tiled"], oracle, processor, rows, edit, gold, capacity, device)

    cases, measurements = {}, {}
    expected = torch.cat([scores for scores, _ in gold])
    expected[:, list(oracle.config.media_ids)] = -torch.inf
    first_tokens = expected.argmax(-1, keepdim=True)
    for backend in ("sdpa", "tiled"):
        for policy, bound in _POLICIES.items():
            name = f"{backend}_{policy}"
            engine = LlavaBatcher(models[backend], max_batch_size=bound, max_kv_bytes=capacity)
            audits = {}
            for side in ("left", "right"):
                inputs = engine.prepare(rows, policy=policy, padding_side=side, project=True, reserve_tokens=steps)
                batch = engine.prefill_prepared(inputs)
                if not torch.equal(batch.greedy(), first_tokens):
                    raise AssertionError("First text token differs from the isolated eager run")
                audits[side] = _validate_case(engine, batch, gold, continuation)
                del batch
            # Retain the right-padded projected inputs for timing. Scope
            # each output to a single timed call so no prior KV stays live.
            cases[name] = (engine, inputs)
            plan = inputs.plan
            measurements[name] = {
                "policy": policy, "max_batch_size": bound,
                "text_query_chunk_size": engine.model.config.text_query_chunk_size,
                "groups": [{"rows": g.rows, "width": g.width} for g in plan.groups],
                "physical_slots": plan.padded_tokens, "kv_bytes": plan.kv_bytes,
                "reserved_kv_bytes": plan.reserved_kv_bytes, "checks": audits, "samples": [],
            }

    order = list(cases)
    schedule = []
    for _ in range(repeats):
        schedule.append(order)
        for name in order:
            engine, inputs = cases[name]
            start, base = _start(device, True)
            batch = engine.prefill_prepared(inputs)
            elapsed, peak = _reading(device, start, base)
            errors = _check(batch, gold)
            measurements[name]["samples"].append({
                "ms": elapsed, "baseline_bytes": base, "extra_peak_bytes": peak, "errors": errors,
            })
            del batch
        order = order[1:] + order[:1]
    for entry in measurements.values():
        samples = entry["samples"]
        entry["median_ms"] = median(sample["ms"] for sample in samples)
        entry["extra_peak_bytes"] = (max(sample["extra_peak_bytes"] for sample in samples)
                                     if device.type == "cuda" else None)
    return {
        "schema": "coai.llava_batches.v1", "family": family, "synthetic": True, "seed": seed,
        "torch": str(torch.__version__), "device": str(device), "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(oracle.embedding.weight.dtype), "length": length, "tile_size": tile_size,
        "query_chunk_size": query_chunk_size, "steps": steps, "lengths": lengths,
        "max_kv_bytes": capacity, "bytes_per_token": unit, "first_tokens": first_tokens[:, 0].tolist(),
        "prefix_replay": replay, "atol": _TOL, "rtol": _TOL, "padding_side": "right",
        "repeats": repeats, "schedule": schedule, "measurements": measurements,
    }


def _run_cli(argv, benchmark, description):
    """Run an offline LLaVA benchmark and optionally create an exclusive JSON file."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="llava_next")
    parser.add_argument("--device", default="cpu")
    for name in ("length", "tile-size", "query-chunk-size", "seed", "steps", "repeats"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark(**options), indent=2, allow_nan=False)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(data)
    return 0


def main(argv=None):
    """Compare retained LLaVA batches."""
    return _run_cli(argv, benchmark_llava_batches, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
