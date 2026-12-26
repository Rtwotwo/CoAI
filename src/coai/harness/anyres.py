"""Audit projected tile reuse under local edits to LLaVA-NeXT images.

Each policy receives the same ordered requests with the same decoder KV
budget. Whole-image and tile projections share a fixed total allowance.
All correctness checks and CLIP hooks run separately from latency trials.

https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/benchmark_utils.html
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from statistics import median
from typing import Sequence

import torch
from torch import Tensor

from ..generation import MultimodalPrefixCache
from ..models import AutoModelForImageTextToText, LlavaNextConfig, LlavaNextProcessor
from ..models.vision_language.llava_next.anyres import batch_layouts
from .video_prefix import _TOLERANCES, _error, _timed, _verify


@dataclass(frozen=True)
class AnyResEdit:
    """One unpadded processor prompt and a [1, tokens] text-only target.

    A trace belongs to one logical session. Give requests distinct labels
    suitable for sharing in reports. The report never stores image data,
    prompt IDs or token logits.
    """

    name: str
    prompt: dict[str, Tensor]
    answer: Tensor


def _check_edit(model, edit):
    """Validate the forced continuation before allocating any attention matrix."""
    if not isinstance(edit, AnyResEdit) or not isinstance(edit.name, str) or not edit.name.strip():
        raise ValueError("Each edit needs a nonempty name")
    inputs = edit.prompt
    if not isinstance(inputs, dict) or set(inputs) != {
        "input_ids", "attention_mask", "image_sizes", "pixel_values",
    }:
        raise ValueError("Supply all four fields of an unlabelled LLaVA-NeXT image prompt")
    ids, mask, answer = inputs["input_ids"], inputs["attention_mask"], edit.answer
    device = model.embedding.weight.device
    if any(not isinstance(x, Tensor) or x.device != device for x in (*inputs.values(), answer)):
        raise ValueError("Keep all prompt and answer tensors on the model device")
    if (ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long or not ids.numel()
            or ids.shape != mask.shape or not mask.eq(1).all()):
        raise ValueError("Expected a single unpadded prompt")
    if (answer.ndim != 2 or answer.size(0) != 1 or not answer.numel() or answer.dtype != torch.long
            or answer.min() < 0 or answer.max() >= model.config.vocab_size
            or (answer == model.config.image_token_id).any()):
        raise ValueError("Expected one nonempty row of text answer IDs")
    if ids.size(1) + answer.size(1) > model.config.text_config.max_position_embeddings:
        raise ValueError("The prompt and answer exceed the text context")
    layouts = batch_layouts(model.config, inputs["image_sizes"])
    return sum(item.tiles for item in layouts)


def _verification(model, edit, store, direct, tolerance, chunk):
    """Measure true CLIP inputs with a hook and validate every decoder layer."""
    visits = []

    def count_tiles(module, args, output):
        visits.append(len(output))

    with model.vision_tower.register_forward_hook(count_tiles):
        result = store.prefill(edit.prompt, namespace="edits")
    if store.tile_info().max_bytes and sum(visits) != result.usage.tile_misses:
        raise AssertionError("Tile misses disagree with the observed CLIP batch size")
    teacher = dict(edit.prompt)
    teacher["input_ids"] = torch.cat((teacher["input_ids"], edit.answer), 1)
    teacher["attention_mask"] = torch.ones_like(teacher["input_ids"], dtype=torch.bool)
    checks = _verify(model, edit.prompt, teacher, edit.answer, result, direct, chunk, tolerance, edit.name)
    return {
        "clip_batches": visits, "encoded_tiles": sum(visits), "usage": asdict(result.usage),
        "kv_bytes": store.info().tensor_bytes, "image_bytes": store.feature_info().tensor_bytes,
        "tile_bytes": store.tile_info().tensor_bytes, "checks": checks,
    }


def _policy_report(records, store, times):
    checks = [row["checks"] for row in records]
    return {
        "encoded_tiles": sum(row["encoded_tiles"] for row in records),
        "tower_calls": sum(len(row["clip_batches"]) for row in records),
        "matched_tokens": sum(sum(row["usage"]["matched_tokens"]) for row in records),
        "checked_labels": sum(row["labels"] for row in checks),
        "max_kv_error": max(max(row[field].values()) for row in checks
                            for field in ("prefill_kv_error", "final_kv_error")),
        "max_logit_error": max(row[field] for row in checks
                               for field in ("max_prefill_error", "max_decode_error", "max_forward_error")),
        "max_nll_error": max(row["max_nll_error"] for row in checks),
        "text_argmax_changes": sum(row["text_argmax_changes"] for row in checks),
        "images": asdict(store.feature_info()), "tiles": asdict(store.tile_info()),
        "peak_projection_bytes": max(row["image_bytes"] + row["tile_bytes"] for row in records),
        "trace_ms": times, "median_ms": median(times),
    }


@torch.no_grad()
def replay_anyres(
    model, edits: Sequence[AnyResEdit], *, max_bytes=8 << 20, projection_bytes=4 << 20,
    repeats=1, block_size=64, decode_chunk_size=1,
):
    """Compare full recomputation, whole images, tiles and a split budget.

    The model must already be in evaluation mode. Reports compare the
    same model, activations and dtype, including when supplied by a user
    from a local checkpoint. Each timed replay starts with empty stores.
    Timings include content hashing, projection assembly, prefill, final
    logits and private KV snapshots. They exclude the processor and the
    held-out answer check. Use a small trace for a large checkpoint.
    """
    if not isinstance(model.config, LlavaNextConfig) or any(m.training for m in model.modules()):
        raise ValueError("Provide an evaluation-mode LLaVA-NeXT model")
    if (any(type(x) is not int or x <= 0 for x in (
            max_bytes, block_size, projection_bytes, repeats, decode_chunk_size))
            or projection_bytes < 2):
        raise ValueError("Use positive integer options with a splittable projection budget")
    device = model.embedding.weight.device
    dtype = str(model.embedding.weight.dtype).removeprefix("torch.")
    if dtype not in _TOLERANCES or device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA with a supported floating dtype")
    tolerance = _TOLERANCES[dtype]
    edits = tuple(edits)
    counts = [_check_edit(model, edit) for edit in edits]
    if not edits or len({edit.name for edit in edits}) != len(edits):
        raise ValueError("Supply a nonempty trace with distinct edit names")
    split = projection_bytes // 2
    budgets = {
        "images": (projection_bytes, 0), "tiles": (0, projection_bytes),
        "both": (split, projection_bytes - split),
    }

    def new_stores():
        return {
            key: MultimodalPrefixCache(
                model, max_bytes=max_bytes, block_size=block_size,
                max_feature_bytes=images, max_tile_bytes=tiles, coalesce_kv=True,
            )
            for key, (images, tiles) in budgets.items()
        }

    # Independent full forwards and incremental cache replays serve as warm-up.
    stores = new_stores()
    trace = []
    references = []
    for edit, count in zip(edits, counts, strict=True):
        direct = model.prefill(**edit.prompt)
        references.append(direct[0])
        row = {"name": edit.name, "input_tiles": count, "tokens": edit.prompt["input_ids"].numel()}
        for key, store in stores.items():
            row[key] = _verification(model, edit, store, direct, tolerance, decode_chunk_size)
            if row[key]["image_bytes"] + row[key]["tile_bytes"] > projection_bytes:
                raise AssertionError("Combined projection budget exceeded")
        trace.append(row)
        del direct
    summary = {}
    for key, store in stores.items():
        summary[key] = (asdict(store.feature_info()), asdict(store.tile_info()))
    del store, stores

    methods = ("direct", *budgets)
    times = {key: [] for key in methods}
    for trial in range(repeats):
        stores = new_stores()
        elapsed = dict.fromkeys(methods, 0.)
        for index, edit in enumerate(edits):
            # Rotate the first implementation at each request and across trials.
            offset = (trial + index) % len(methods)
            for key in methods[offset:] + methods[:offset]:
                if key == "direct":
                    duration, output = _timed(device, lambda: model.prefill(**edit.prompt))
                    logits = output[0]
                else:
                    duration, output = _timed(
                        device, lambda: stores[key].prefill(edit.prompt, namespace="edits"),
                    )
                    if asdict(output.usage) != trace[index][key]["usage"]:
                        raise AssertionError("Timed cache behavior differs from verification")
                    logits = output.logits
                _error(logits, references[index], tolerance, edit.name + " timed logits")
                elapsed[key] += duration
                del output, logits
        for key in methods:
            times[key].append(elapsed[key])
        for key, store in stores.items():
            if (asdict(store.feature_info()), asdict(store.tile_info())) != summary[key]:
                raise AssertionError("Timed projection occupancy differs from verification")
        del store
        if trial + 1 < repeats:
            del stores

    results = {"direct": {"encoded_tiles": sum(counts), "trace_ms": times["direct"],
                          "median_ms": median(times["direct"])}}
    for key in budgets:
        results[key] = _policy_report([row[key] for row in trace], stores[key], times[key])
    return {
        "schema": "coai.anyres_edits.v1", "device": str(device), "dtype": dtype,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "max_bytes": max_bytes, "projection_bytes": projection_bytes,
        "block_size": block_size, "decode_chunk_size": decode_chunk_size, "repeats": repeats,
        "atol": tolerance[0], "rtol": tolerance[1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "vision_parameters": sum(p.numel() for p in model.vision_tower.parameters()),
        "summary": results, "steps": trace,
    }


def _synthetic_edits(config, device, seed):
    """Produce physical image edits before resizing, including a changed canvas."""
    processor = LlavaNextProcessor(config)
    side = config.vision_config.image_size
    rng = torch.Generator().manual_seed(seed ^ 0xC0A1)
    original = torch.rand(3, side * 2, side * 2, generator=rng).mul_(2).sub_(1)
    changed = original.clone()
    changed[:, side // 4:side // 2, side // 4:side // 2].neg_()
    again = changed.clone()
    again[:, side + side // 4:side + side // 2, side + side // 4:side + side // 2].neg_()
    # Swapping the lower quadrants changes their positions and the overview.
    # The final crop changes the selected AnyRes canvas from 2x2 to 1x2.
    swapped = again.clone()
    swapped[:, side:] = again[:, side:].roll(side, dims=2)
    answer = torch.tensor([[17, 18, 19, 2]], device=device)
    requests = (
        ("cold", original, 5, 9),
        ("upper_left", changed, 5, 9),
        ("lower_right", again, 5, 9),
        ("swap_detail", swapped, 5, 9),
        ("new_header", swapped, 6, 9),
        ("new_question", swapped, 6, 10),
        ("crop", swapped[:, :side], 6, 10),
        ("repeat", swapped[:, :side], 6, 10),
    )
    for name, image, prefix, question in requests:
        prompt = processor([[[1, prefix], image, [question, 8]]], device=device)
        yield AnyResEdit(name, prompt, answer)


def benchmark_anyres(*, profile="tiny", device="cpu", dtype="float32", seed=17, **options):
    """Run the same synthetic edits through a small or CLIP-L/14-336 vision tower.

    The clip-l profile uses the complete published vision geometry with
    random weights, but a narrow two-layer text decoder and projector.
    The option measures the cost of the visual encoder, not a released
    end-to-end 7B checkpoint. Use replay_anyres for checkpoint experiments.
    """
    if profile not in ("tiny", "clip-l") or dtype not in _TOLERANCES:
        raise ValueError("Choose tiny or clip-l with a supported floating dtype")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Choose a nonnegative 32-bit seed")
    config = LlavaNextConfig(attention_backend="sdpa")
    if profile == "clip-l":
        vision = LlavaNextConfig.released("7b").vision_config
        config = replace(config, vision_config=vision, image_grid_pinpoints=None,
                         text_config=replace(config.text_config, max_position_embeddings=4096))
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
        model.to(device=device, dtype=getattr(torch, dtype))
    edits = tuple(_synthetic_edits(config, model.embedding.weight.device, seed))
    report = replay_anyres(model, edits, **options)
    report.update(profile=profile, seed=seed, synthetic=True, random_initialization=True,
                  vision_config=config.vision_config.to_dict(), text_hidden_size=config.text_config.hidden_size)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=("tiny", "clip-l"), default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_TOLERANCES), default="float32")
    for name, default in (("seed", 17), ("repeats", 1), ("block-size", 64), ("decode-chunk-size", 1),
                          ("max-bytes", 8 << 20), ("projection-bytes", 4 << 20)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path, help="Also save the report to a new JSON file")
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_anyres(**options), allow_nan=False, indent=2)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
