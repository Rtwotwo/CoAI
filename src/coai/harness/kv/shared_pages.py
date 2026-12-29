"""Replay identical image prompts with private or shared pages in a fixed KV pool.

Time submission through the first step and through the last token, including
one cancellation and a replacement. Use at least two decode steps so the
replacement joins while the survivors still hold the prompt. Active KV
counts unique live pages at the first step. Both engines retain the entire
preallocated pool.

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


def _requests(batches, initial, width, steps, shared):
    """Check the exact delivery schedule, including the interrupted request."""
    rows = {name: {"prompt_tokens": width, "tokens": [], "logprobs": [], "matched_tokens": []}
            for name in (*initial, "late")}
    replaced = initial[:-1] + ["late"]
    for tick, batch in enumerate(batches):
        expected = initial if tick == 0 else replaced
        if tick == steps + 1:
            expected = ["late"]
        if len(batch) != len(expected) or {event.request_id for event in batch} != set(expected):
            raise AssertionError(f"Unexpected requests at step {tick}")
        for event in batch:
            name = event.request_id
            row = rows[name]
            index = len(row["tokens"])
            matched = width if shared and name != initial[0] else 0
            if (event.index != index or event.prompt_tokens != width or event.matched_tokens != matched
                    or event.finish_reason != ("length" if index == steps else None)):
                raise AssertionError(f"Unexpected history for request {name} at step {tick}")
            if not math.isfinite(event.logprob):
                raise AssertionError(f"Non-finite log probability for request {name}")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
            row["matched_tokens"].append(event.matched_tokens)
    return rows


def _clock(device, measure):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter() if measure else None


def _trace(model, row, width, limits, *, backend, shared, steps, page_size, measure):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=page_size,
                               share_prefix_pages=shared)
    pool_bytes = engine.pool_bytes
    if pool_bytes != limits.max_kv_bytes:
        raise AssertionError("Expected the complete page-aligned KV budget in both pools")
    initial = [str(i) for i in range(limits.max_active)]
    image, question = row
    prompts = {name: [image.clone(), question.copy()] for name in (*initial, "late")}

    def submit(name):
        engine.submit(name, prompts[name], namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())

    start = _clock(device, measure)
    for name in initial:
        submit(name)
    first = engine.step()
    ready = _clock(device, measure)
    live = engine.info()
    if shared:
        first_pages = engine.page_info()
    if not engine.cancel(initial[-1]):
        raise AssertionError("Expected to cancel a live duplicate")
    submit("late")
    # The replacement starts one iteration behind the surviving requests.
    remaining = [engine.step() for _ in range(steps + 1)]
    finish = _clock(device, measure)

    count = len(initial)
    if live.active != count or live.waiting or live.waiting_bytes or live.resident_bytes:
        raise AssertionError("Expected simultaneous admission with no resident store")
    end = engine.info()
    if (not engine.idle or end.completed != count or end.cancelled != 1 or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes):
        raise AssertionError("Expected one cancellation and all remaining requests to retire")
    sample = {
        "elapsed_ms": (finish - start) * 1000 if measure else None,
        "first_step_ms": (ready - start) * 1000 if measure else None,
        "pool_bytes": pool_bytes, "active_kv_bytes": live.active_kv_bytes,
        "used_kv_bytes": live.used_kv_bytes, "resident_bytes": live.resident_bytes,
        "generated_tokens": len(first) + sum(map(len, remaining)),
        "completed": end.completed, "cancelled": end.cancelled,
        "requests": _requests([first, *remaining], initial, width, steps, shared),
    }
    page_bytes = page_size * kv_bytes_per_token(model)
    borrowed = (count - 1) * (width // page_size) if shared else 0
    if shared:
        last_pages = engine.page_info()
        if (first_pages.cold_forwards != 1 or first_pages.full_hits != count - 1
                or last_pages.cold_forwards != 1 or last_pages.full_hits != count):
            raise AssertionError("Expected one cold prefill and a full hit for every duplicate")
        if (first_pages.borrowed_pages != borrowed or first_pages.active_pages * page_bytes != live.active_kv_bytes
                or last_pages.active_pages or last_pages.borrowed_pages or last_pages.idle_pages):
            raise AssertionError("Inconsistent shared page accounting")
        sample.update(first_pages=asdict(first_pages), end_pages=asdict(last_pages))
    if live.active_kv_bytes != pool_bytes - borrowed * page_bytes:
        raise AssertionError("Active KV must count each live page once")
    return sample


def _check(sample, reference):
    difference = 0.
    for name, row in sample["requests"].items():
        expected = reference["requests"][name]
        if row["tokens"] != expected["tokens"]:
            raise AssertionError(f"Greedy tokens differ from private decode for request {name}")
        scores = torch.tensor(row["logprobs"], dtype=torch.float32)
        target = torch.tensor(expected["logprobs"], dtype=torch.float32)
        torch.testing.assert_close(scores, target, atol=3e-5, rtol=3e-5,
                                   msg=lambda msg: f"Logprobs differ for request {name}\n{msg}")
        difference = max(difference, float((scores - target).abs().max()))
    return difference


@torch.no_grad()
def benchmark_shared_pages(
    family="llama4", *, device="cpu", length=64, requests=4, steps=4, page_size=16, repeats=3, seed=314,
):
    """Warm up both policies, then alternate fresh engines on one seeded FP32 model."""
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("Expected a positive question length up to 4096")
    if type(requests) is not int or requests < 2:
        raise ValueError("Expected at least two simultaneous requests")
    # Decode retires finished requests before admitting the next prompt.
    if type(steps) is not int or steps < 2:
        raise ValueError("Use at least two decode steps to keep a prompt live for the replacement")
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

    model, rows, (width,), single = _prepare(family, seed, (length,), steps, page_size, device)
    prompt, = encode_prompts(model.config, rows)
    queued = sum(t.numel() * t.element_size() for t in prompt.values())
    # All rows have the same padded width and rounded private decode horizon.
    limits = replace(
        single, max_kv_bytes=requests * single.max_kv_bytes, resident_bytes=0,
        max_active=requests, max_waiting=requests, max_waiting_bytes=requests * queued,
        max_prefill_tokens=requests * width, max_decode_tokens=requests * (width + steps),
    )
    backend = "paged_cuda" if device.type == "cuda" else "paged"

    def replay(name, *, measure):
        return _trace(model, rows[0], width, limits, backend=backend, shared=name == "shared",
                      steps=steps, page_size=page_size, measure=measure)

    reference = replay("private", measure=False)
    errors = {"private": 0., "shared": _check(replay("shared", measure=False), reference)}
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], _check(sample, reference))
            samples[name].append(sample)
        order.reverse()
    return {
        "schema": "coai.shared_pages.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "prompt_tokens": width, "requests": requests, "steps": steps,
        "cancelled_id": str(requests - 1), "replacement_id": "late", "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {name: {
            "decode_backend": backend, "share_prefix_pages": name == "shared",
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
    for flag in ("length", "requests", "steps", "page-size", "repeats", "seed"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark_shared_pages(**args)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(result, allow_nan=False, indent=2)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
