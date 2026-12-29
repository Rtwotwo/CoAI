"""Compare whole-image and tile-limited LLaVA-NeXT projection on a text edit.

Each fresh engine sees a wide image and a square image twice. The edit
changes one token before both images, retaining complete text pages and
both projections. Work counters are cumulative within the pair. Only the
untimed warm-up instruments CLIP. Timings start at submission and end at
the first and last tokens. CUDA peaks are extra allocated bytes above each
request's starting allocation. Use a dedicated process for CUDA measurements.

https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import torch

from ...generation.prefill_inputs import encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoModelForImageTextToText, LlavaNextConfig
from ..kv.host_planning import _validate
from .vision_budget import _LOGPROB_ATOL, _PHASES, _compare, _request, _summary


_PATCH_SIZE = 4


@dataclass(frozen=True)
class _Geometry:
    """Processor payload, physical tile costs and complete cached projections."""

    tiles_per_image: list[int]
    processor_pixel_bytes: int
    tile_input_bytes: int
    tile_patches: int
    projection_bytes: int


def _prepare(device, length, steps, page_size, seed, tile_size):
    base = LlavaNextConfig()
    vision = replace(base.vision_config, image_size=tile_size, patch_size=_PATCH_SIZE)
    # Regenerate the default grid in units of the requested CLIP side.
    config = replace(base, vision_config=vision, image_grid_pinpoints=None)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    prefix = torch.randint(24, 96, (length,), generator=rng, device="cpu").tolist()
    images = [torch.rand(3, h, 2 * tile_size, generator=rng, device="cpu", dtype=torch.float32)
              for h in (tile_size, 2 * tile_size)]
    media = [images[0], [40], images[1], [41]]
    rows = {"cold": [prefix + [24], *media], "warm": [prefix + [25], *media]}

    # Singleton processor outputs have no inter-image padding on the tile axis.
    prompt, *singletons = encode_prompts(config, [rows["cold"], *[[image] for image in images]])
    counts = [p["pixel_values"].size(1) for p in singletons]
    if counts != [3, 5]:
        raise AssertionError("Expected one overview plus two and four detail views")
    pixels = prompt["pixel_values"]
    width = prompt["input_ids"].size(1)
    capacity = width + steps
    text = config.text_config
    if capacity > text.max_position_embeddings:
        config = replace(config, text_config=replace(text, max_position_embeddings=capacity))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
    model.to(device=device, dtype=torch.float32)

    image_tokens = int(prompt["input_ids"].eq(config.image_token_id).sum())
    geometry = _Geometry(
        tiles_per_image=counts, processor_pixel_bytes=pixels.nbytes,
        tile_input_bytes=pixels[0, 0].nbytes, tile_patches=(tile_size // _PATCH_SIZE) ** 2,
        projection_bytes=image_tokens * text.hidden_size * model.embedding.weight.element_size(),
    )
    page_bytes = page_size * kv_bytes_per_token(model)
    limits = ContinuousLimits(
        max_kv_bytes=((capacity + page_size - 1) // page_size) * page_bytes,
        resident_bytes=length // page_size * page_bytes, max_active=1, max_waiting=1,
        max_waiting_bytes=sum(t.nbytes for t in prompt.values()),
        max_prefill_tokens=width, max_decode_tokens=capacity,
    )
    return model, rows, limits, geometry


def _check_work(pair, geometry, cap, visits):
    """Derive expected calls independently from the image owning each real tile."""
    counts = geometry.tiles_per_image
    owners = [i for i, count in enumerate(counts) for _ in range(count)]
    size = len(owners) if cap is None else cap
    groups = [owners[i:i + size] for i in range(0, len(owners), size)]
    peak = max(map(len, groups))
    peak_images = max(len(set(group)) for group in groups)
    split = sum(sum(i in group for group in groups) > 1 for i in range(len(counts)))
    if visits is not None:
        calls = [{"tiles": len(group), "input_bytes": len(group) * geometry.tile_input_bytes}
                 for group in groups]
        if visits != {"cold": calls, "warm": []}:
            raise AssertionError(f"Unexpected physical CLIP calls {visits}")
    work = {
        "images": len(counts), "batches": len(groups), "peak_images": peak_images,
        "input_bytes": len(owners) * geometry.tile_input_bytes, "padding_bytes": 0,
        "patches": len(owners) * geometry.tile_patches, "padding_patches": 0,
        "peak_input_bytes": peak * geometry.tile_input_bytes, "peak_patches": peak * geometry.tile_patches,
    }
    tiles = None if cap is None else {"tiles": len(owners), "peak_tiles": peak, "split_images": split}
    for phase in _PHASES:
        result = pair[phase]
        if result["work_info"] != work or result["anyres_work_info"] != tiles:
            raise AssertionError(f"Unexpected {phase} tower work, expected {work} and {tiles}")
        if result["vision"] != {
            "images": len(counts), "misses": len(counts), "hits": len(counts) if phase == "warm" else 0,
            "coalesced": 0, "evictions": 0, "bypasses": 0, "batches": len(groups),
            "peak_batch_images": peak_images, "tensor_bytes": geometry.projection_bytes,
            "max_bytes": geometry.projection_bytes,
        }:
            raise AssertionError(f"Unexpected {phase} projection cache accounting")


def _summarize(samples):
    summary = _summary(samples)
    summary["peak_incremental_bytes"] = {
        phase: max(pair[phase]["incremental_peak_bytes"] for pair in samples)
        if samples[0][phase]["baseline_bytes"] is not None else None
        for phase in _PHASES
    }
    return summary


@torch.no_grad()
def benchmark_anyres_budget(
    *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314, max_tiles=2, tile_size=16,
):
    """Alternate fresh count-only and tile-capped engines on one FP32 model.

    length counts shared text tokens. Each request emits its admission
    token plus steps further tokens. tile_size is the CLIP side in pixels.
    Both policies have room to retain the two complete image projections.
    """
    device = _validate("llava_next", device, length, steps, page_size, repeats, seed)
    if type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("max_tiles must be a positive integer")
    if type(tile_size) is not int or tile_size < 1 or tile_size % _PATCH_SIZE:
        raise ValueError("tile_size must be a positive integer multiple of 4")
    model, rows, limits, geometry = _prepare(device, length, steps, page_size, seed, tile_size)
    images = [part for part in rows["cold"] if isinstance(part, torch.Tensor)]
    options = dict(
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        page_size=page_size, share_prefix_pages=True, direct_suffix=True, plan_on_cpu=True,
        batch_vision=True, vision_cache_bytes=geometry.projection_bytes, max_vision_batch_images=len(images),
    )
    policies = {"count_only": None, "capped": max_tiles}
    matched = length // page_size * page_size

    def replay(name, visits=None):
        cap = policies[name]
        engine = ContinuousBatcher(model, limits, **options, max_vision_batch_tiles=cap)
        pair = {}

        def observe(module, args):
            pixels, = args
            visits[phase].append({"tiles": len(pixels), "input_bytes": pixels.nbytes})

        hook = model.vision_tower.register_forward_pre_hook(observe) if visits is not None else nullcontext()
        with hook:
            for phase in _PHASES:
                result = _request(engine, phase, rows[phase], matched if phase == "warm" else 0,
                                  steps, visits is None)
                # _request synchronizes the last token without resetting the first-step peak.
                baseline = result["baseline_bytes"]
                result["incremental_peak_bytes"] = (
                    torch.cuda.max_memory_allocated(device) - baseline if baseline is not None else None
                )
                result["anyres_work_info"] = asdict(engine.anyres_work_info()) if cap is not None else None
                pair[phase] = result
        _check_work(pair, geometry, cap, visits)
        if (engine.clear_namespace("bench") or engine.page_info().idle_pages
                or engine.vision_info().tensor_bytes or engine.info().completed != 2):
            raise AssertionError("Expected two completed requests and full namespace cleanup")
        return pair

    audit = {name: {phase: [] for phase in _PHASES} for name in policies}
    reference = replay("count_only", audit["count_only"])
    errors = {"count_only": 0., "capped": _compare(replay("capped", audit["capped"]), reference)}
    samples = {name: [] for name in policies}
    order = list(policies)
    for _ in range(repeats):
        for name in order:
            pair = replay(name)
            errors[name] = max(errors[name], _compare(pair, reference))
            samples[name].append(pair)
        errors["capped"] = max(errors["capped"], _compare(samples["capped"][-1], samples["count_only"][-1]))
        order.reverse()

    return {
        "schema": "coai.anyres_budget.v1", "synthetic": True, "family": "llava_next", "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "edit_markers": {name: row[0][-1] for name, row in rows.items()},
        "media_start": length + 1, "prompt_tokens": limits.max_prefill_tokens,
        "images": len(images), "unique_images": len(images), "image_shapes": [list(x.shape) for x in images],
        "image_dtype": str(images[0].dtype), "tile_size": tile_size, "patch_size": _PATCH_SIZE,
        "max_tiles": max_tiles, **asdict(geometry),
        "steps": steps, "page_size": page_size, "limits": asdict(limits),
        "bytes_per_token": kv_bytes_per_token(model), "warmup": 1, "repeats": repeats,
        "logprob_atol": _LOGPROB_ATOL, "max_logprob_error": errors,
        "measurements": {
            name: {**options, "max_vision_batch_tiles": cap, "warmup_clip_calls": audit[name],
                   **_summarize(samples[name])} for name, cap in policies.items()
        },
    }


def main(argv=None):
    """Print strict JSON and optionally save the same report to a new file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="shared text tokens")
    parser.add_argument("--steps", type=int, default=argparse.SUPPRESS, help="decode steps after the first token")
    parser.add_argument("--max-tiles", type=int, default=argparse.SUPPRESS, help="real views per capped CLIP call")
    parser.add_argument("--tile-size", type=int, default=argparse.SUPPRESS, help="CLIP side in pixels, multiple of 4")
    for flag in ("page-size", "repeats", "seed"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = json.dumps(benchmark_anyres_budget(**args), allow_nan=False, indent=2)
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
