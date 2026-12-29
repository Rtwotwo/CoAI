"""Compare serial and batched cold prefill with shared image prompt pages.

Submit independent rows followed by an exact copy of row zero. Cancel row
zero after the first step and replay it while the copy is still decoding.
Both clocks start before submission. The total includes cancellation, late
admission and all remaining decode steps, but excludes pool construction.

https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher
from .paged_continuous import _prepare


def _limits(model, rows, widths, base, steps, page_size):
    """Reserve the entire initial burst. The replay takes the cancelled row's place."""
    prompts = encode_prompts(model.config, rows)
    queued = sum(t.numel() * t.element_size() for p in (*prompts, prompts[0]) for t in p.values())
    initial = [*widths, widths[0]]
    count = len(initial)
    padded = count * max(initial)
    pages = sum((width + steps + page_size - 1) // page_size for width in initial)
    pages = max(pages, (padded + page_size - 1) // page_size)
    return replace(
        base, max_kv_bytes=pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=count, max_waiting=count, max_waiting_bytes=queued,
        max_prefill_tokens=padded, max_decode_tokens=count * (max(initial) + steps),
    )


def _requests(batches, widths, steps):
    """Check delivery, including partial hits on common image markers at small page sizes."""
    initial = [str(i) for i in range(len(widths) + 1)]
    survivors = initial[1:] + ["late"]
    rows = {name: {"prompt_tokens": width, "tokens": [], "logprobs": [], "matched_tokens": []}
            for name, width in zip([*initial, "late"], [*widths, widths[0], widths[0]], strict=True)}
    for tick, batch in enumerate(batches):
        expected = initial if tick == 0 else survivors
        if tick == steps + 1:
            expected = ["late"]
        if [event.request_id for event in batch] != expected:
            raise AssertionError(f"Unexpected requests at step {tick}")
        for event in batch:
            name = event.request_id
            row = rows[name]
            index = len(row["tokens"])
            width = row["prompt_tokens"]
            matched = event.matched_tokens
            exact = name in (initial[-1], "late")
            if (event.index != index or event.prompt_tokens != width
                    or event.finish_reason != ("length" if index == steps else None)
                    or not 0 <= matched <= width or (matched == width) != exact
                    or (index and matched != row["matched_tokens"][0])):
                raise AssertionError(f"Unexpected history for request {name} at step {tick}")
            if not math.isfinite(event.logprob):
                raise AssertionError(f"Non-finite log probability for request {name}")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
            row["matched_tokens"].append(matched)
    return rows


def _clock(device, measure):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter() if measure else None


def _trace(model, rows, widths, limits, *, backend, batched, steps, page_size, measure):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=page_size,
                               share_prefix_pages=True, batch_shared_prefill=batched)
    pool_bytes = engine.pool_bytes
    if pool_bytes != limits.max_kv_bytes:
        raise AssertionError("Expected the same page-aligned pool for both policies")
    # Make both replays independent objects before starting the submission clock.
    prompts = [[image.clone(), question.copy()] for image, question in (*rows, rows[0], rows[0])]
    late = prompts.pop()

    def submit(name, row):
        engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())

    start = _clock(device, measure)
    for i, row in enumerate(prompts):
        submit(str(i), row)
    first = engine.step()
    ready = _clock(device, measure)
    first_tokens = engine.last_step.prefill_tokens
    live = engine.info()
    pages = engine.page_info()
    if not engine.cancel("0"):
        raise AssertionError("Expected to cancel the original request")
    submit("late", late)
    second = engine.step()
    late_tokens = engine.last_step.prefill_tokens
    remaining = [engine.step() for _ in range(steps)]
    finish = _clock(device, measure)

    count = len(prompts)
    if live.active != count or live.waiting or live.waiting_bytes or live.resident_bytes:
        raise AssertionError("Expected all initial requests to be active with no idle cache")
    end = engine.info()
    final = engine.page_info()
    if (not engine.idle or end.completed != count or end.cancelled != 1 or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or final.active_pages or final.borrowed_pages or final.idle_pages):
        raise AssertionError("Expected one cancellation and all remaining requests to retire")
    batches = [first, second, *remaining]
    requests = _requests(batches, widths, steps)
    if (pages.full_hits != 1 or final.full_hits != 2 or late_tokens
            or final.cold_forwards != pages.cold_forwards or final.partial_hits != pages.partial_hits):
        raise AssertionError("Expected exact hits for the duplicate and the late replay")
    # Each multirow cold call replaces one singleton call per participating row.
    cold_rows = pages.cold_forwards - pages.cold_batches + pages.batched_rows
    if (cold_rows + pages.partial_hits != len(rows)
            or first_tokens != sum(e.prompt_tokens - e.matched_tokens for e in first) + pages.padding_columns):
        raise AssertionError("Inconsistent cold rows or padded prefill work")
    if not batched and (pages.cold_batches or pages.batched_rows or pages.padding_columns):
        raise AssertionError("Serial prefill must use unpadded singletons")
    if batched and page_size == 16 and (pages.cold_batches != 1 or pages.batched_rows != len(rows)
                                        or pages.cold_forwards != 1):
        raise AssertionError("Expected a single cold batch of all distinct rows")
    page_bytes = page_size * kv_bytes_per_token(model)
    if (pages.borrowed_pages < widths[0] // page_size
            or pages.active_pages * page_bytes != live.active_kv_bytes
            or pages.active_pages + pages.borrowed_pages != pages.logical_pages):
        raise AssertionError("Inconsistent live page accounting")
    return {
        "elapsed_ms": (finish - start) * 1000 if measure else None,
        "first_step_ms": (ready - start) * 1000 if measure else None,
        "first_prefill_tokens": first_tokens, "late_prefill_tokens": late_tokens,
        "first_pages": asdict(pages), "end_pages": asdict(final),
        "pool_bytes": pool_bytes, "active_kv_bytes": live.active_kv_bytes,
        "used_kv_bytes": live.used_kv_bytes, "resident_bytes": live.resident_bytes,
        "generated_tokens": sum(map(len, batches)), "completed": end.completed,
        "cancelled": end.cancelled, "requests": requests,
    }


def _check(sample, reference):
    difference = 0.
    for name, row in sample["requests"].items():
        expected = reference["requests"][name]
        if row["tokens"] != expected["tokens"]:
            raise AssertionError(f"Greedy tokens differ from serial prefill for request {name}")
        scores = torch.tensor(row["logprobs"], dtype=torch.float32)
        target = torch.tensor(expected["logprobs"], dtype=torch.float32)
        torch.testing.assert_close(scores, target, atol=3e-5, rtol=3e-5,
                                   msg=lambda msg: f"Logprobs differ for request {name}\n{msg}")
        difference = max(difference, float((scores - target).abs().max()))
    return difference


@torch.no_grad()
def benchmark_shared_prefill(
    family="llama4", *, device="cpu", lengths=(32, 48, 64), steps=3, page_size=16, repeats=3, seed=314,
):
    """Warm up each policy, then alternate fresh engines on the same seeded FP32 model."""
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if (not isinstance(lengths, (list, tuple)) or len(lengths) < 2
            or any(type(n) is not int or not 1 <= n <= 4096 for n in lengths)):
        raise ValueError("Expected at least two positive question lengths up to 4096")
    if type(steps) is not int or steps < 2:
        raise ValueError("Use at least two decode steps to keep the duplicate live for replay")
    if type(page_size) is not int or not 1 <= page_size < 2**30:
        raise ValueError("Expected a positive integer page size below 2**30")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a positive integer repetition count")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or available CUDA")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError("Select CPU or available CUDA")

    model, rows, widths, base = _prepare(family, seed, lengths, steps, page_size, device)
    limits = _limits(model, rows, widths, base, steps, page_size)
    backend = "paged_cuda" if device.type == "cuda" else "paged"

    def replay(name, *, measure):
        return _trace(model, rows, widths, limits, backend=backend, batched=name == "batched",
                      steps=steps, page_size=page_size, measure=measure)

    reference = replay("serial", measure=False)
    errors = {"serial": 0., "batched": _check(replay("batched", measure=False), reference)}
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], _check(sample, reference))
            samples[name].append(sample)
        order.reverse()
    return {
        "schema": "coai.shared_prefill.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_lengths": list(lengths), "prompt_lengths": widths, "steps": steps, "page_size": page_size,
        "requests": len(rows) + 1, "duplicate_id": str(len(rows)), "cancelled_id": "0", "replacement_id": "late",
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {name: {
            "decode_backend": backend, "share_prefix_pages": True, "batch_shared_prefill": name == "batched",
            "median_elapsed_ms": median(s["elapsed_ms"] for s in items),
            "median_first_step_ms": median(s["first_step_ms"] for s in items),
            "samples": items,
        } for name, items in samples.items()},
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=argparse.SUPPRESS)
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
        result = benchmark_shared_prefill(**args)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(result, allow_nan=False, indent=2)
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
