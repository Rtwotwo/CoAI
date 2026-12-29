"""Compare serial and batched image projection in one packed decoder forward.

A live text parent supplies the shared pages. Four independent edits each
insert one image. Repeated images have separate CPU storage and no retained
projection cache. Both clocks start at edit submission. The first includes
one parent decode and edit admission. The total includes cancellation and
all remaining edit tokens. Run CUDA measurements in a dedicated process
because the allocator peak counters are device-wide.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoConfig, AutoModelForImageTextToText
from coai.harness.kv import packed_suffix
from coai.harness.kv import paged_suffix


_TAILS = (1, 7, 23, 47)
_MIXED_ASPECT = ("qwen3_vl", "qwen2_5_vl", "mistral3", "ministral3_vl")


def _prepare(family, seed, length, steps, page_size, device):
    """Size the model and pool from the unpadded native prompt widths."""
    config = AutoConfig.for_model(family)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    prefix = torch.randint(24, 96, (length,), generator=rng, device="cpu").tolist()
    # A square keeps Llama 4 and InternVL at one projection unit per image.
    # https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
    width = 32 if family in _MIXED_ASPECT else 16
    images = [torch.rand(3, 16, w, generator=rng, device="cpu") for w in (16, width)]
    # Distinct ordinary IDs before the image separate the first missing
    # page keys, even when two requests contain byte-identical pixels.
    markers = (i for i in range(24, 96) if i not in config.media_ids)
    rows = {"original": [prefix + [next(markers)]]}
    for i, size in enumerate(_TAILS):
        tail = torch.randint(24, 96, (size,), generator=rng, device="cpu").tolist()
        rows[f"edit{i}"] = [prefix + [next(markers)], images[i % 2], tail]

    prompts = encode_prompts(config, list(rows.values()))
    widths = {name: p["input_ids"].size(1) for name, p in zip(rows, prompts, strict=True)}
    parent, *edits = widths.values()
    for row, prompt in zip(rows.values(), prompts, strict=True):
        if prompt["input_ids"][0, :length + 1].tolist() != row[0]:
            raise AssertionError("Expected the shared text and distinct marker before any image")
    # Reserve a third emission for the parent so it can be cancelled after
    # the second even when the edits need only one more decode step.
    capacities = [parent + max(steps, 2), *(n + steps for n in edits)]
    text = config.text_config
    if max(capacities) > text.max_position_embeddings:
        config = replace(config, text_config=replace(text, max_position_embeddings=max(capacities)))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
    model.to(device=device, dtype=torch.float32)
    pages = sum((n + page_size - 1) // page_size for n in capacities)
    queued = sum(t.numel() * t.element_size() for p in prompts[1:] for t in p.values())
    limits = ContinuousLimits(
        max_kv_bytes=pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=len(rows), max_waiting=len(edits), max_waiting_bytes=queued,
        max_prefill_tokens=sum(edits), max_decode_tokens=sum(capacities[1:]),
    )
    return model, rows, widths, limits


def _check_vision(parent, final):
    """Only projection work added by the four edits belongs to the comparison."""
    if (final.misses - parent.misses != 2 or final.coalesced - parent.coalesced != 2
            or final.batches - parent.batches != 1 or final.hits != parent.hits
            or final.peak_batch_images != max(parent.peak_batch_images, 2)):
        raise AssertionError("Expected two new projections and two duplicates in one vision batch")
    for snapshot in (parent, final):
        if snapshot.max_bytes or snapshot.images or snapshot.tensor_bytes or snapshot.evictions:
            raise AssertionError("Expected zero vision retention")


def _trace(model, rows, widths, limits, *, backend, batched, steps, page_size, measure):
    """Replay one burst on a fresh engine, with both peaks above the live parent."""
    device = model.embedding.weight.device
    engine = ContinuousBatcher(
        model, limits, decode_backend=backend, page_size=page_size, share_prefix_pages=True,
        direct_suffix=True, batch_suffix=True, batch_vision=batched, vision_cache_bytes=0,
    )
    pool_bytes = engine.pool_bytes
    if pool_bytes != limits.max_kv_bytes:
        raise AssertionError("Expected a complete page-aligned pool for both policies")
    prompts = {name: [part.clone() if isinstance(part, torch.Tensor) else part.copy() for part in row]
               for name, row in rows.items()}
    engine.submit("original", prompts.pop("original"), namespace="bench",
                  max_new_tokens=max(3, steps + 1), stop_token_ids=())
    prime = engine.step()
    if engine.info().active != 1 or engine.last_step.prefill_tokens != widths["original"]:
        raise AssertionError("Expected a live cold parent before submitting edits")
    parent_vision = engine.vision_info() if batched else None

    start, baseline = paged_suffix._start(device, measure)
    for name, row in prompts.items():
        engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    first = engine.step()
    first_ms, first_peak = paged_suffix._reading(device, start, baseline)
    admission = engine.last_step
    pages, live = engine.page_info(), engine.info()
    if not engine.cancel("original"):
        raise AssertionError("Expected to cancel the parent after edit admission")
    remaining = [engine.step() for _ in range(steps)]
    elapsed, peak = paged_suffix._reading(device, start, baseline)

    vision = engine.vision_info() if batched else None
    if batched:
        _check_vision(parent_vision, vision)
    count = len(prompts)
    if admission.prefill_group != tuple(prompts) or admission.prefill_strategy != "packed_suffix":
        raise AssertionError("Expected all edits in a single FIFO packed suffix admission")
    if live.active != count + 1 or live.waiting or live.waiting_bytes or live.resident_bytes:
        raise AssertionError("Expected all edits and the parent to be live together")
    end, final = engine.info(), engine.page_info()
    if (not engine.idle or end.completed != count or end.cancelled != 1 or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or final.logical_pages or final.active_pages or final.borrowed_pages or final.idle_pages):
        raise AssertionError("Expected all edits to finish and all pages to be released")

    # All complete shared pages contain only text. The first changed ID
    # precedes every image, including its native delimiters and placeholders.
    matched = (widths["original"] - 1) // page_size * page_size
    batches = [prime, first, *remaining]
    requests = packed_suffix._requests(batches, widths, matched, steps)
    computed = admission.prefill_tokens
    if computed != sum(widths[name] - matched for name in prompts):
        raise AssertionError("Expected unpadded suffix work including every image")
    borrowed = count * matched
    copied = sum(widths.values()) - borrowed
    for snapshot in (pages, final):
        if (snapshot.cold_forwards != 1 or snapshot.cold_batches or snapshot.batched_rows
                or snapshot.full_hits or snapshot.partial_hits != count or snapshot.direct_hits != count
                or snapshot.restored_columns or snapshot.padding_columns or snapshot.direct_columns != computed
                or snapshot.suffix_batches != 1 or snapshot.suffix_rows != count or snapshot.copied_columns != copied):
            raise AssertionError("Inconsistent packed suffix work or batch counters")
    unit = kv_bytes_per_token(model)
    if (pages.borrowed_pages * page_size != borrowed
            or pages.active_pages + pages.borrowed_pages != pages.logical_pages
            or pages.logical_pages * page_size * unit != pool_bytes
            or pages.active_pages * page_size * unit != live.active_kv_bytes
            or (copied + 1) * unit != live.used_kv_bytes):
        raise AssertionError("Inconsistent live page accounting")
    return {
        "elapsed_ms": elapsed, "first_step_ms": first_ms, "baseline_bytes": baseline,
        "first_incremental_peak_bytes": first_peak, "incremental_peak_bytes": peak,
        "pool_bytes": pool_bytes, "active_kv_bytes": live.active_kv_bytes,
        "used_kv_bytes": live.used_kv_bytes, "resident_bytes": live.resident_bytes,
        "prefill_strategy": admission.prefill_strategy, "matched_tokens": matched, "computed_tokens": computed,
        "restored_columns": pages.restored_columns, "direct_columns": pages.direct_columns,
        "suffix_batches": pages.suffix_batches, "suffix_rows": pages.suffix_rows,
        "first_pages": asdict(pages), "end_pages": asdict(final),
        "parent_vision": asdict(parent_vision) if batched else None,
        "vision": asdict(vision) if batched else None,
        "generated_tokens": sum(map(len, batches)), "completed": end.completed, "cancelled": end.cancelled,
        "requests": requests,
    }


@torch.no_grad()
def benchmark_vision_suffix(
    family="llama4", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
):
    """Alternate fresh engines on one FP32 model after warming both policies.

    length counts shared text tokens. Each edit changes the next token,
    adds an image, then appends the indicated number of text tokens in
    suffixes. Every edit emits its admission token plus steps more tokens.
    """
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("Expected a positive shared text length up to 4096")
    if type(page_size) is not int or not 1 <= page_size <= length:
        raise ValueError("Choose a positive page size that fits in the shared text prefix")
    if any(type(n) is not int or n < 1 for n in (steps, repeats)):
        raise ValueError("Expected positive integer steps and repeats")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or available CUDA")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError("Select CPU or available CUDA")

    model, rows, widths, limits = _prepare(family, seed, length, steps, page_size, device)
    backend = "paged_cuda" if device.type == "cuda" else "paged"

    def replay(name, *, measure):
        return _trace(model, rows, widths, limits, backend=backend, batched=name == "batched",
                      steps=steps, page_size=page_size, measure=measure)

    reference = replay("serial", measure=False)
    errors = {"serial": 0., "batched": packed_suffix._check(replay("batched", measure=False), reference)}
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], packed_suffix._check(sample, reference))
            samples[name].append(sample)
        order.reverse()

    return {
        "schema": "coai.vision_suffix.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "suffixes": list(_TAILS), "prompt_tokens": widths,
        "media_start": length + 1, "images": len(_TAILS), "unique_images": 2,
        "image_shapes": [list(row[1].shape) for name, row in rows.items() if name != "original"],
        "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {
            name: {**paged_suffix._summary(backend, True, items), "batch_suffix": True,
                   "batch_vision": name == "batched", "vision_cache_bytes": 0}
            for name, items in samples.items()
        },
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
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
        result = benchmark_vision_suffix(**args)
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
