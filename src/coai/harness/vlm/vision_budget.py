"""Compare count-only and byte/patch-limited vision calls in the shared queue.

Each fresh engine runs one four-image prompt, then changes a text token
before all four images. The edit reuses complete text pages and cached
projections. Both clocks start before submission. first_step_ms ends at
the first token and elapsed_ms includes the remaining decode steps.
CUDA peaks are extra allocated bytes above the live model, pool and any
retained projections. Run in a dedicated process when resetting peaks.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from statistics import median

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoConfig, AutoModelForImageTextToText
from coai.harness.kv import paged_suffix
from ..kv.host_planning import _VISION_BYTES, _validate


_PHASES = ("cold", "warm")
_LOGPROB_ATOL = 1e-5


@dataclass(frozen=True)
class _Cost:
    """Tower input for an entire native prompt, including its packed canvas."""

    units: int
    input_bytes: int
    patches: int


def _cost(config, prompt):
    """Count from processor tensors independently of the scheduler's counters.

    Single-image prompts remove inter-image padding. AnyRes retains all
    crops of an image together. Each native InternVL or Llama 4 tile can
    be scheduled separately. Qwen already exposes raw patch rows.
    https://github.com/Rtwotwo/CoAI/blob/main/src/coai/generation/prefill_inputs.py
    """
    pixels = prompt["pixel_values"]
    size = pixels.nbytes
    if "image_grid_thw" in prompt:
        return _Cost(len(prompt["image_grid_thw"]), size, len(pixels))
    if "pixel_attention_mask" in prompt:
        size += prompt["pixel_attention_mask"].nbytes
        units = pixels.size(1)
    else:
        units = len(pixels)
    patch = config.vision_config.patch_size
    ph, pw = (patch, patch) if isinstance(patch, int) else patch
    # Count complete convolution windows on each canvas, including all crops.
    h, w = pixels.shape[-2:]
    canvases = math.prod(pixels.shape[:-3])
    return _Cost(units, size, canvases * (h // ph) * (w // pw))


def _prepare(family, device, length, steps, page_size, seed):
    config = AutoConfig.for_model(family)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    prefix = torch.randint(24, 96, (length,), generator=rng, device="cpu").tolist()
    short, long = 16, 32
    if family in ("mistral3", "ministral3_vl"):
        short = 8
    elif family in ("smolvlm", "idefics3"):
        short, long = 8, 16
    images = []
    for h, w in [(short, long), (long, short)] * 2:
        # LLaVA accepts rectangular images as raw RGB and center crops to CLIP.
        # https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/preprocessor_config.json
        if family == "llava":
            image = torch.randint(256, (3, h, w), generator=rng, device="cpu", dtype=torch.uint8)
        else:
            image = torch.rand(3, h, w, generator=rng, device="cpu", dtype=torch.float32)
        images.append(image)

    media = [part for i, image in enumerate(images) for part in (image, [40 + i])]
    rows = {"cold": [prefix + [24], *media], "warm": [prefix + [25], *media]}
    prompt, *singletons = encode_prompts(config, [rows["cold"], *[[image] for image in images]])
    packed = _cost(config, prompt)
    costs = [_cost(config, p) for p in singletons]
    unit = _Cost(1, costs[0].input_bytes // costs[0].units, costs[0].patches // costs[0].units)
    if (sum(c.units for c in costs) != packed.units or packed.units % 2
            or any(c.input_bytes != unit.input_bytes * c.units or c.patches != unit.patches * c.units
                   for c in costs)):
        raise AssertionError("Expected equal-cost projection units for both orientations")

    width = prompt["input_ids"].size(1)
    capacity = width + steps
    text = config.text_config
    if capacity > text.max_position_embeddings:
        config = replace(config, text_config=replace(text, max_position_embeddings=capacity))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
    model.to(device=device, dtype=torch.float32)
    page_bytes = page_size * kv_bytes_per_token(model)
    # Keep only complete shared text pages idle between the two requests.
    limits = ContinuousLimits(
        max_kv_bytes=((capacity + page_size - 1) // page_size) * page_bytes,
        resident_bytes=length // page_size * page_bytes, max_active=1, max_waiting=1,
        max_waiting_bytes=sum(t.nbytes for t in prompt.values()),
        max_prefill_tokens=width, max_decode_tokens=capacity,
    )
    return model, rows, limits, packed, unit


def _request(engine, phase, row, matched, steps, measure):
    """Time just one submission and generation, excluding cloning and validation."""
    prompt = [part.clone() if isinstance(part, torch.Tensor) else part.copy() for part in row]
    device = engine.model.embedding.weight.device
    start, baseline = paged_suffix._start(device, measure)
    engine.submit(phase, prompt, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    first = engine.step()
    first_ms, peak = paged_suffix._reading(device, start, baseline)
    admission = engine.last_step
    remaining = [engine.step() for _ in range(steps)]
    elapsed, _ = paged_suffix._reading(device, start, baseline)

    width = engine.limits.max_prefill_tokens
    if (admission.prefill_group != (phase,) or admission.prefill_tokens != width - matched
            or not engine.idle):
        raise AssertionError(f"Unexpected {phase} prefill or completion")
    events = []
    for index, batch in enumerate([first, *remaining]):
        event, = batch
        if (event.request_id != phase or event.index != index or event.prompt_tokens != width
                or event.matched_tokens != matched or event.finish_reason != ("length" if index == steps else None)):
            raise AssertionError(f"Unexpected {phase} history at step {index}")
        if not math.isfinite(event.logprob):
            raise AssertionError(f"Non-finite {phase} log probability")
        events.append(event)
    pages = engine.page_info()
    if (pages.cold_forwards != 1 or pages.direct_hits != int(phase == "warm")
            or pages.direct_columns != (width - matched if matched else 0)
            or pages.logical_pages or pages.restored_columns or pages.full_hits):
        raise AssertionError(f"Unexpected {phase} shared page work")
    return {
        "first_step_ms": first_ms, "elapsed_ms": elapsed, "baseline_bytes": baseline,
        "first_incremental_peak_bytes": peak, "computed_tokens": admission.prefill_tokens,
        "matched_tokens": events[0].matched_tokens, "tokens": [e.token_id for e in events],
        "logprobs": [e.logprob for e in events], "pages": asdict(pages),
        "vision": asdict(engine.vision_info()), "work_info": asdict(engine.vision_work_info()),
    }


def _check_work(pair, packed, unit, capped):
    """Reconcile physical tower work with the independent processor sizes."""
    cold, warm = pair["cold"], pair["warm"]
    n = packed.units
    batches = n // 2 if capped else 1
    size = n * unit.input_bytes if capped else packed.input_bytes
    patches = n * unit.patches if capped else packed.patches
    expected = {
        "batches": batches, "images": n, "input_bytes": size, "patches": patches,
        "padding_bytes": size - n * unit.input_bytes, "padding_patches": patches - n * unit.patches,
        "peak_input_bytes": size // batches, "peak_patches": patches // batches, "peak_images": n // batches,
    }
    if cold["work_info"] != expected or warm["work_info"] != expected:
        raise AssertionError(f"Unexpected tower work, expected {expected}")
    vision = cold["vision"]
    if (vision["images"] != n or vision["misses"] != n or vision["hits"] or vision["coalesced"]
            or vision["evictions"] or vision["bypasses"] or vision["batches"] != batches
            or vision["peak_batch_images"] != n // batches
            or not 0 < vision["tensor_bytes"] <= vision["max_bytes"] == _VISION_BYTES
            or warm["vision"] != {**vision, "hits": n}):
        raise AssertionError("Expected distinct cold misses and only resident projection hits on edit")


def _compare(sample, reference):
    """Check every emitted token and bound absolute FP32 drift from regrouping."""
    worst = 0.
    for phase in _PHASES:
        actual, expected = sample[phase], reference[phase]
        for key in ("tokens", "matched_tokens"):
            if actual[key] != expected[key]:
                raise AssertionError(f"{phase} {key} differ from count-only replay")
        for a, b in zip(actual["logprobs"], expected["logprobs"], strict=True):
            error = abs(a - b)
            if not math.isfinite(error) or error > _LOGPROB_ATOL:
                raise AssertionError(f"{phase} log probability error {error} exceeds FP32 tolerance")
            worst = max(worst, error)
    return worst


def _summary(samples):
    medians = {}
    peaks = {}
    for phase in _PHASES:
        medians[phase] = {key: median(pair[phase][key] for pair in samples)
                          for key in ("first_step_ms", "elapsed_ms")}
        values = [pair[phase]["first_incremental_peak_bytes"] for pair in samples]
        peaks[phase] = max(values) if values[0] is not None else None
    return {"medians": medians, "peak_first_incremental_bytes": peaks, "samples": samples}


@torch.no_grad()
def benchmark_vision_budget(
    family="mistral3", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
):
    """Warm both policies on one FP32 model, then alternate fresh engine pairs.

    length counts shared text tokens. Each request generates its admission
    token plus steps more tokens. Both caps fit two equal-cost units, with
    units measured separately to exclude inter-image Pixtral padding.
    """
    device = _validate(family, device, length, steps, page_size, repeats, seed)
    model, rows, limits, packed, unit = _prepare(family, device, length, steps, page_size, seed)
    options = dict(
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        page_size=page_size, share_prefix_pages=True, direct_suffix=True, plan_on_cpu=True,
        batch_vision=True, vision_cache_bytes=_VISION_BYTES, max_vision_batch_images=packed.units,
    )
    policies = {
        "count_only": dict(max_vision_batch_bytes=None, max_vision_batch_patches=None),
        "capped": dict(max_vision_batch_bytes=2 * unit.input_bytes, max_vision_batch_patches=2 * unit.patches),
    }
    matched = length // page_size * page_size

    def replay(name, measure=False):
        engine = ContinuousBatcher(model, limits, **options, **policies[name])
        pair = {
            phase: _request(engine, phase, rows[phase], matched if phase == "warm" else 0, steps, measure)
            for phase in _PHASES
        }
        _check_work(pair, packed, unit, name == "capped")
        if (engine.clear_namespace("bench") or engine.page_info().idle_pages
                or engine.vision_info().tensor_bytes or engine.info().completed != 2):
            raise AssertionError("Expected two completed requests and full namespace cleanup")
        return pair

    reference = replay("count_only")
    errors = {"count_only": 0., "capped": _compare(replay("capped"), reference)}
    samples = {name: [] for name in policies}
    order = list(policies)
    for _ in range(repeats):
        for name in order:
            pair = replay(name, measure=True)
            errors[name] = max(errors[name], _compare(pair, reference))
            samples[name].append(pair)
        # Also enforce the bound directly within each timed pair.
        errors["capped"] = max(errors["capped"], _compare(samples["capped"][-1], samples["count_only"][-1]))
        order.reverse()

    images = [part for part in rows["cold"] if isinstance(part, torch.Tensor)]
    return {
        "schema": "coai.vision_budget.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "edit_markers": {name: row[0][-1] for name, row in rows.items()},
        "media_start": length + 1, "prompt_tokens": limits.max_prefill_tokens,
        "images": len(images), "unique_images": len(images), "image_shapes": [list(x.shape) for x in images],
        "image_dtype": str(images[0].dtype), "projection_units": packed.units,
        "unit_input_bytes": unit.input_bytes, "unit_patches": unit.patches,
        "steps": steps, "page_size": page_size, "limits": asdict(limits),
        "bytes_per_token": kv_bytes_per_token(model), "warmup": 1, "repeats": repeats,
        "logprob_atol": _LOGPROB_ATOL, "max_logprob_error": errors,
        "measurements": {
            name: {**options, **policy, **_summary(samples[name])} for name, policy in policies.items()
        },
    }


def main(argv=None):
    """Print strict JSON and optionally save the same report to a new file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="mistral3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="shared text tokens")
    for flag in ("steps", "page-size", "repeats", "seed"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark_vision_budget(**args)
        data = json.dumps(result, allow_nan=False, indent=2)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    if path:
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
        except OSError as exc:
            parser.error(str(exc))
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
