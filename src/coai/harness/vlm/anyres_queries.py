"""Measure LLaVA-NeXT query tiling with shared projections and editable KV.

The direct pass starts from the same projected CLIP features on all three
decoders. A separate trace starts with raw processor tensors and reuses
both prefix and tile caches. Neither timer includes correctness checks or
the subsequent greedy continuation. The untimed oracle recomputes each
prompt independently from pixels on the original eager decoder.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from statistics import median

import torch

from ...generation import MultimodalPrefixCache
from ...generation.prefill_inputs import kv_bytes_per_token
from ...models import AutoModelForImageTextToText, LlavaNextProcessor
from .anyres_budget import _PATCH_SIZE, _prepare
from ..kv.host_planning import _validate
from ..kv.paged_suffix import _reading, _start


_PHASES = ("projected", "cold", "text_edit", "pixel_edit", "restore")
_ATOL = 3e-5
_RTOL = 3e-5


@dataclass(frozen=True)
class _Trace:
    """Immutable inputs and expected hit boundaries shared by all backends."""

    prompts: dict
    projected: dict
    width: int
    first_end: int
    max_tiles: int
    block_size: int
    projection_bytes: int
    tile_bytes: int
    kv_budget: int

    def new_cache(self, model):
        return MultimodalPrefixCache(
            model, max_bytes=self.kv_budget, block_size=self.block_size, coalesce_kv=True,
            max_feature_bytes=2 * self.projection_bytes, max_tile_bytes=10 * self.tile_bytes,
            max_tiles_per_call=self.max_tiles,
        )

    def verify_usage(self, phase, usage):
        # The separator is a single token. Editing it preserves image one.
        # The next request also matches that new separator. Its pixel edit
        # changes only the overview and the upper-left detail of image two.
        expected = {
            "cold": (0, 0, 0, 2, 0, 8),
            "text_edit": (self.first_end, 1, 1, 0, 0, 0),
            "pixel_edit": (self.first_end + 1, 1, 0, 1, 3, 2),
            "restore": (self.width, 2, 0, 0, 0, 0),
        }
        actual = (
            usage.matched_tokens[0], usage.matched_images[0], usage.projected_hits,
            usage.projected_misses, usage.tile_hits, usage.tile_misses,
        )
        if usage.valid_tokens != (self.width,) or actual != expected[phase]:
            raise AssertionError(f"Unexpected {phase} cache work {actual}, expected {expected[phase]}")


def _trace(model, row, geometry, device, max_tiles, block_size):
    """Create an inter-image token change and an independent spatial edit."""
    text_edit = list(row)
    text_edit[2] = [42]
    pixel_edit = list(text_edit)
    pixel_edit[3] = pixel_edit[3].clone()
    side = model.config.vision_config.image_size
    region = pixel_edit[3][:, :side // 2, :side // 2]
    region.add_(1.0)
    processor = LlavaNextProcessor(model.config)
    prompts = {name: processor([parts], device=device) for name, parts in (
        ("cold", row), ("text_edit", text_edit), ("pixel_edit", pixel_edit),
    )}
    cold = prompts["cold"]
    prompts["restore"] = cold
    width = cold["input_ids"].size(1)
    projected = dict(cold)
    pixels = projected.pop("pixel_values")
    features = model.get_image_features(pixels, cold["image_sizes"], max_tiles_per_call=max_tiles)
    projected["image_hidden_states"] = features
    first_end = len(row[0]) + len(features[0])
    changed = (pixels[1] != prompts["pixel_edit"]["pixel_values"][1]).flatten(1).any(1)
    if changed.tolist() != [True, True, False, False, False]:
        raise AssertionError("Expected one changed overview and one changed detail view")
    if not all(p["input_ids"].shape == (1, width) and p["attention_mask"].all() for p in prompts.values()):
        raise AssertionError("The edit trace must keep the same unpadded prompt length")
    # At most three complete prompts, even if every token were a trie edge.
    vector = model.config.text_config.hidden_size * model.embedding.weight.element_size()
    return _Trace(prompts, projected, width, first_end, max_tiles, block_size, geometry.projection_bytes,
                  vector * geometry.tile_patches, 3 * width * (kv_bytes_per_token(model) + vector))


def _models(eager, device, query_chunk_size):
    """Construct all candidates before measurement and keep the caller's RNG unchanged."""
    models = {"eager": eager}
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        for name, chunk in (("sdpa", None), ("tiled", query_chunk_size)):
            config = replace(eager.config, attention_backend="sdpa", text_query_chunk_size=chunk)
            model = AutoModelForImageTextToText.from_config(config).eval().to(device)
            model.load_state_dict(eager.state_dict(), strict=True)
            models[name] = model
    return models


def _delta(actual, expected):
    torch.testing.assert_close(actual, expected, atol=_ATOL, rtol=_RTOL)
    return (actual - expected).abs().amax().item()


def _token(logits, media):
    """Match generation's text-only vocabulary without modifying reference scores."""
    scores = logits.clone()
    scores[..., list(media)] = -torch.inf
    return scores.argmax(-1).reshape(1, 1)


def _oracle(model, prompt, steps):
    """Keep full prompt logits and an independent history for each next-token check."""
    result = model.inspect(**prompt, use_cache=True)
    logits = result.logits[:, -1]
    cache = result.past_key_values
    history = []
    for step in range(steps + 1):
        token = _token(logits, model.config.media_ids)
        history.append((logits, cache, token))
        if step < steps:
            scores, cache = model.decode(token, cache)
            logits = scores[:, -1]
    return result.logits, history


def _verify(model, logits, state, history):
    """Check both planes of every layer before and after each decoder append."""
    logit_error = kv_error = 0.0
    tokens = []
    for step, (target, gold, token) in enumerate(history):
        logit_error = max(logit_error, _delta(logits, target))
        torch.testing.assert_close(state.key_mask, gold.key_mask)
        torch.testing.assert_close(state.next_position, gold.next_position)
        for layer, reference in zip(state.kv.layers, gold.kv.layers, strict=True):
            if layer.keys() != reference.keys() or layer.keys() != {"key", "value"}:
                raise AssertionError("Expected both K and V in each Llama layer")
            for name in ("key", "value"):
                kv_error = max(kv_error, _delta(layer[name], reference[name]))
        predicted = _token(logits, model.config.media_ids)
        if not torch.equal(predicted, token):
            raise AssertionError(f"Greedy text token differs at step {step}")
        tokens.append(predicted.item())
        if step + 1 < len(history):
            scores, state = model.decode(predicted, state)
            logits = scores[:, -1]
    return {"tokens": tokens, "max_logit_error": logit_error, "max_kv_error": kv_error}


def _read_phase(model, trace, store, phase, device, measure, oracle):
    """Stop timing before inspecting the returned KV, logits or cache counters."""
    start, baseline = _start(device, measure)
    if phase == "projected":
        logits, state = model.prefill(**trace.projected)
        usage = None
    else:
        result = store.prefill(trace.prompts[phase], namespace="anyres")
        logits, state, usage = result.logits, result.cache, result.usage
    elapsed, peak = _reading(device, start, baseline)
    if usage is not None:
        trace.verify_usage(phase, usage)
    errors = _verify(model, logits, state, oracle[1])
    return {
        "elapsed_ms": elapsed, "baseline_bytes": baseline, "incremental_peak_bytes": peak,
        "usage": asdict(usage) if usage is not None else None, **errors,
    }


def _replay(model, trace, device, reference, *, measure):
    """Start every trial with empty application caches, independent of trial order."""
    store = trace.new_cache(model)
    report = {}
    for phase in _PHASES:
        gold = reference["cold" if phase in ("projected", "restore") else phase]
        report[phase] = _read_phase(model, trace, store, phase, device, measure, gold)
    if store.info().evictions or store.tile_info().evictions or store.feature_info().evictions:
        raise AssertionError("A replay cache was too small for the controlled edit trace")
    return report


def _aggregate(samples):
    summary = {}
    for phase in _PHASES:
        trials = [trial[phase] for trial in samples]
        peaks = [row["incremental_peak_bytes"] for row in trials]
        summary[phase] = {
            "median_ms": median(row["elapsed_ms"] for row in trials),
            "incremental_peak_bytes": max(peaks) if peaks[0] is not None else None,
            "max_logit_error": max(row["max_logit_error"] for row in trials),
            "max_kv_error": max(row["max_kv_error"] for row in trials),
        }
    return summary

@torch.no_grad()
def benchmark_anyres_queries(
    *, device="cpu", length=128, steps=3, repeats=3, seed=314, tile_size=16, max_tiles=2, query_chunk_size=32,
):
    """Compare eager, SDPA and query-tiled SDPA on the same random FP32 weights.

    The text prefix contains length tokens before a marker and two images.
    tile_size is a square CLIP input side in pixels. query_chunk_size counts
    fused sequence positions, including image patches and row separators.
    The test covers the first greedy text token and steps subsequent tokens.
    Reported times stop at the first logits. CUDA allocation peaks include
    the private KV returned to the caller. No CPU allocator estimate is made.
    """
    block = min(64, length) if type(length) is int else 1
    device = _validate("llava_next", device, length, steps, block, repeats, seed)
    if type(tile_size) is not int or tile_size < 1 or tile_size % _PATCH_SIZE:
        raise ValueError("tile_size must be a positive multiple of four")
    for name, value in (("max_tiles", max_tiles), ("query_chunk_size", query_chunk_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    eager, rows, limits, geometry = _prepare(device, length, steps, block, seed, tile_size)
    if query_chunk_size >= limits.max_prefill_tokens:
        raise ValueError("Choose a query_chunk_size smaller than the fused prompt to exercise tiling")
    models = _models(eager, device, query_chunk_size)
    trace = _trace(eager, rows["cold"], geometry, device, max_tiles, block)
    reference = {
        phase: _oracle(eager, trace.prompts[phase], steps) for phase in ("cold", "text_edit", "pixel_edit")
    }
    checks = {}
    for name, model in models.items():
        # Compare every vocabulary score at every physical position, including
        # those preceding the edit. The timed path projects only the last row.
        checks[name] = {
            phase: _delta(model(**trace.prompts[phase], max_tiles_per_call=max_tiles), full)
            for phase, (full, _) in reference.items()
        }
        _replay(model, trace, device, reference, measure=False)

    order = list(models)
    schedule = []
    trials = {name: [] for name in models}
    for _ in range(repeats):
        schedule.append(order)
        for name in order:
            trial = _replay(models[name], trace, device, reference, measure=True)
            trials[name].append(trial)
        order = order[1:] + order[:1]

    return {
        "schema": "coai.anyres_queries.v1", "family": "llava_next", "synthetic": True,
        "device": str(device), "dtype": str(eager.embedding.weight.dtype), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": torch.get_num_threads(), "seed": seed, "shared_text_tokens": length,
        "prompt_tokens": trace.width, "first_image_end": trace.first_end, "tile_size": tile_size,
        "patch_size": _PATCH_SIZE, "max_tiles": max_tiles, "query_chunk_size": query_chunk_size,
        "block_size": block, "steps": steps, "repeats": repeats, "schedule": schedule, "warmup": 1,
        "kv_budget": trace.kv_budget, "bytes_per_token": kv_bytes_per_token(eager),
        "text_config": eager.config.text_config.to_dict(), "atol": _ATOL, "rtol": _RTOL,
        "measurements": {
            name: {
                "attention_backend": model.config.attention_backend,
                "text_query_chunk_size": model.config.text_query_chunk_size,
                "max_full_logit_error": checks[name], "summary": _aggregate(trials[name]), "trials": trials[name],
            } for name, model in models.items()
        },
    }


def main(argv=None):
    """Print strict JSON and optionally write an exclusive report file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="shared leading text tokens")
    parser.add_argument("--tile-size", type=int, default=argparse.SUPPRESS, help="side of a CLIP input in pixels")
    parser.add_argument("--max-tiles", type=int, default=argparse.SUPPRESS, help="maximum views in a CLIP call")
    parser.add_argument("--query-chunk-size", type=int, default=argparse.SUPPRESS, help="SDPA rows per tile")
    for flag in ("steps", "seed", "repeats"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path is not None and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark_anyres_queries(**options), allow_nan=False, indent=2)
        if path is not None:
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
