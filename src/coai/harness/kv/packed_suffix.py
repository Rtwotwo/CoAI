"""Compare serial and packed direct suffix prefill over a live image prompt.

Both clocks start just before submitting the edits. The first reading
includes one decode of the parent and the first token of every edit.
The total includes cancellation of the parent and all subsequent tokens.
CUDA peaks share a baseline with the live parent and fixed pool allocated.
Run in a dedicated process because CUDA peak counters are device-wide.

https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher, ContinuousLimits
from coai.harness.kv import paged_suffix
from .shared_prefill import _check as _check_scores


def _prepare(family, seed, length, suffixes, images, steps, page_size, device):
    """Check native image boundaries and context on the longest question."""
    longest = max(suffixes)
    model, row, _, media_end, _ = paged_suffix._prepare(
        family, seed, length + longest, longest, images, steps, page_size, device,
    )
    *pixels, question = row
    # Use the same ordinary vocabulary as the synthetic question generator.
    # A unique first tail ID makes even the first missing page independent.
    markers = [i for i in range(24, 96) if i not in model.config.media_ids]
    if len(suffixes) >= len(markers):
        raise ValueError("Too many edits for distinct ordinary first tail tokens")
    rows = {"original": [*pixels, question[:length] + [markers[0]]]}
    for i, size in enumerate(suffixes):
        edited = question[:length + size]
        edited[length] = markers[i + 1]
        rows[f"edit{i}"] = [*pixels, edited]

    prompts = encode_prompts(model.config, list(rows.values()))
    widths = {name: p["input_ids"].size(1) for name, p in zip(rows, prompts, strict=True)}
    # The original needs a third emission reserved so it can be cancelled
    # after its second token, even when the edits have just one decode step.
    parent, *edits = widths.values()
    capacities = [parent + max(steps, 2), *(width + steps for width in edits)]
    pages = sum((capacity + page_size - 1) // page_size for capacity in capacities)
    queued = sum(t.numel() * t.element_size() for p in prompts[1:] for t in p.values())
    limits = ContinuousLimits(
        max_kv_bytes=pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=len(rows), max_waiting=len(edits), max_waiting_bytes=queued,
        max_prefill_tokens=sum(edits), max_decode_tokens=sum(capacities[1:]),
    )
    return model, rows, widths, media_end, limits


def _requests(batches, widths, matched, steps):
    """Check FIFO delivery and all scores, including the interrupted parent."""
    names = list(widths)
    rows = {name: {"prompt_tokens": width, "tokens": [], "logprobs": [], "matched_tokens": []}
            for name, width in widths.items()}
    for tick, batch in enumerate(batches):
        expected = names[:1] if tick == 0 else names if tick == 1 else names[1:]
        if [event.request_id for event in batch] != expected:
            raise AssertionError(f"Unexpected requests at step {tick}")
        for event in batch:
            name = event.request_id
            row = rows[name]
            if (event.index != len(row["tokens"]) or event.prompt_tokens != widths[name]
                    or event.finish_reason != ("length" if tick == steps + 1 else None)
                    or event.matched_tokens != (0 if name == "original" else matched)):
                raise AssertionError(f"Unexpected history for request {name} at step {tick}")
            if not math.isfinite(event.logprob):
                raise AssertionError(f"Non-finite log probability for request {name}")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
            row["matched_tokens"].append(event.matched_tokens)
    return rows


def _trace(model, rows, widths, media_end, limits, *, backend, packed, steps, page_size, measure):
    """Use a fresh engine and independent CPU prompt objects for each run."""
    device = model.embedding.weight.device
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=page_size,
                               share_prefix_pages=True, direct_suffix=True, batch_suffix=packed)
    pool_bytes = engine.pool_bytes
    if pool_bytes != limits.max_kv_bytes:
        raise AssertionError("Expected a complete page-aligned pool for both policies")
    prompts = {name: [*(image.clone() for image in row[:-1]), row[-1].copy()] for name, row in rows.items()}
    engine.submit("original", prompts.pop("original"), namespace="bench",
                  max_new_tokens=max(3, steps + 1), stop_token_ids=())
    prime = engine.step()
    if engine.info().active != 1 or engine.last_step.prefill_tokens != widths["original"]:
        raise AssertionError("Expected a live cold parent before submitting edits")

    start, baseline = paged_suffix._start(device, measure)
    for name, row in prompts.items():
        engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    first = engine.step()
    first_ms, first_peak = paged_suffix._reading(device, start, baseline)
    admission = engine.last_step
    computed = admission.prefill_tokens
    pages, live = engine.page_info(), engine.info()
    if not engine.cancel("original"):
        raise AssertionError("Expected to cancel the live parent after edit admission")
    remaining = [engine.step() for _ in range(steps)]
    elapsed, peak = paged_suffix._reading(device, start, baseline)

    count = len(prompts)
    strategies = ("packed_suffix",) if packed else ("shared_pages", "shared_prefill")
    if admission.prefill_group != tuple(prompts) or admission.prefill_strategy not in strategies:
        raise AssertionError("Expected a single FIFO admission using the requested suffix policy")
    if (len(first) != count + 1 or live.active != count + 1
            or live.waiting or live.waiting_bytes or live.resident_bytes):
        raise AssertionError("Expected all edits and the parent to be live together")
    end, final = engine.info(), engine.page_info()
    if (not engine.idle or end.completed != count or end.cancelled != 1 or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or final.logical_pages or final.active_pages or final.borrowed_pages or final.idle_pages):
        raise AssertionError("Expected all edits to finish and all pages to be released")

    batches = [prime, first, *remaining]
    matched = first[-1].matched_tokens
    requests = _requests(batches, widths, matched, steps)
    if (not media_end <= matched < widths["original"]
            or computed != sum(widths[name] - matched for name in prompts)):
        raise AssertionError("Expected an unpadded partial hit covering all images for every edit")
    for snapshot in (pages, final):
        if (snapshot.cold_forwards != 1 or snapshot.cold_batches or snapshot.batched_rows
                or snapshot.full_hits or snapshot.partial_hits != count or snapshot.direct_hits != count
                or snapshot.restored_columns or snapshot.padding_columns or snapshot.direct_columns != computed
                or snapshot.suffix_batches != int(packed) or snapshot.suffix_rows != (count if packed else 0)):
            raise AssertionError("Inconsistent direct suffix work or batch counters")

    unit = kv_bytes_per_token(model)
    borrowed = pages.borrowed_pages * page_size
    # A native block can resume inside a borrowed page. Its recomputed
    # columns count as forward work but must never be copied over the page.
    copied = sum(widths.values()) - borrowed
    if (not count * matched <= borrowed < count * widths["original"]
            or pages.copied_columns != copied or final.copied_columns != copied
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
        "generated_tokens": sum(map(len, batches)), "completed": end.completed, "cancelled": end.cancelled,
        "requests": requests,
    }


def _check(sample, reference):
    """Compare each packed warmup and timed run against the serial warmup."""
    if list(sample["requests"]) != list(reference["requests"]):
        raise AssertionError("Request order differs from serial prefill")
    for name, row in sample["requests"].items():
        if row["matched_tokens"] != reference["requests"][name]["matched_tokens"]:
            raise AssertionError(f"Prefix matches differ for request {name}")
    return _check_scores(sample, reference)


@torch.no_grad()
def benchmark_packed_suffix(
    family="llama4", *, device="cpu", length=256, suffixes=(1, 7, 23), images=1, steps=3,
    page_size=16, repeats=3, seed=314,
):
    """Warm both direct policies, then alternate fresh engines on one FP32 model.

    length counts shared question tokens. The original appends one token.
    Each edit appends its requested tail and emits one admission token plus
    steps decode tokens. matched_tokens is the common match per edit and
    computed_tokens sums all unpadded work, including native block overlap.
    """
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("Expected a positive shared question length up to 4096")
    if (not isinstance(suffixes, (tuple, list)) or len(suffixes) < 2
            or any(type(n) is not int or not 1 <= n <= 4096 for n in suffixes)):
        raise ValueError("Expected at least two positive suffix lengths up to 4096")
    if type(images) is not int or images not in (1, 2):
        raise ValueError("Expected one or two images")
    if type(page_size) is not int or not 1 <= page_size < 2**30:
        raise ValueError("Expected a positive integer page size below 2**30")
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

    model, rows, widths, media_end, limits = _prepare(
        family, seed, length, suffixes, images, steps, page_size, device,
    )
    backend = "paged_cuda" if device.type == "cuda" else "paged"

    def replay(name, *, measure):
        return _trace(model, rows, widths, media_end, limits, backend=backend, packed=name == "packed",
                      steps=steps, page_size=page_size, measure=measure)

    reference = replay("serial", measure=False)
    errors = {"serial": 0., "packed": _check(replay("packed", measure=False), reference)}
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], _check(sample, reference))
            samples[name].append(sample)
        order.reverse()
    return {
        "schema": "coai.packed_suffix.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "suffixes": list(suffixes), "images": images, "prompt_tokens": widths,
        "media_end": media_end, "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {name: {**paged_suffix._summary(backend, True, items), "batch_suffix": name == "packed"}
                         for name, items in samples.items()},
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="shared question tokens")
    parser.add_argument("--suffixes", type=int, nargs="+", default=argparse.SUPPRESS,
                        help="appended question lengths in admission order")
    parser.add_argument("--images", type=int, choices=(1, 2), default=argparse.SUPPRESS)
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
        result = benchmark_packed_suffix(**args)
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
