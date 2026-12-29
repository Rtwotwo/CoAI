"""Compare packed and paged continuous decode after a single image prefill.

Each request emits one untimed prefill token and then exactly steps tokens.
CUDA peaks cover the decode interval. The incremental baseline includes
live slots or the entire page pool. The total baseline precedes the engine.
Run in a dedicated process because CUDA peak counters are device-wide.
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
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoModelForImageTextToText
from .prefill_benchmark import _workload


def _prepare(family, seed, lengths, steps, page_size, device):
    model, rows = _workload(family, seed, lengths)
    widths = [p["input_ids"].size(1) for p in encode_prompts(model.config, rows)]
    context = max(widths) + steps
    text = model.config.text_config
    if context > text.max_position_embeddings:
        # Rebuild all nested modules with the same seed and a longer text context.
        config = replace(model.config, text_config=replace(text, max_position_embeddings=context))
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            model = AutoModelForImageTextToText.from_config(config).eval()
    model.to(device=device, dtype=torch.float32)
    count = len(widths)
    padded = count * max(widths)
    pages = sum((width + steps + page_size - 1) // page_size for width in widths)
    limits = ContinuousLimits(
        max_kv_bytes=max(padded, pages * page_size) * kv_bytes_per_token(model),
        max_active=count, max_waiting=count, max_prefill_tokens=padded, max_decode_tokens=count * context,
    )
    return model, rows, widths, limits


def _requests(batches, widths, steps):
    requests = {str(i): {"prompt_tokens": width, "tokens": [], "logprobs": []}
                for i, width in enumerate(widths)}
    for index, batch in enumerate(batches):
        if len(batch) != len(widths) or {event.request_id for event in batch} != requests.keys():
            raise AssertionError("Expected one token per request at every step")
        for event in batch:
            row = requests[event.request_id]
            if (event.index != index or event.prompt_tokens != row["prompt_tokens"] or event.matched_tokens
                    or event.finish_reason != ("length" if index == steps else None)):
                raise AssertionError(f"Unexpected history for request {event.request_id} at step {index}")
            if not math.isfinite(event.logprob):
                raise AssertionError("Non-finite token log probability")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
    return requests


def _trace(model, rows, widths, limits, *, backend, steps, page_size, measure):
    device = model.embedding.weight.device
    cuda = measure and device.type == "cuda"
    unit = kv_bytes_per_token(model)
    if cuda:
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
    if backend == "packed":
        engine = ContinuousBatcher(model, limits)
    else:
        engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=page_size)
    # A paged engine also owns every unassigned whole page in its budget.
    page_bytes = page_size * unit
    expected = 0 if backend == "packed" else limits.max_kv_bytes // page_bytes * page_bytes
    pool_bytes = engine.pool_bytes
    if pool_bytes != expected:
        raise AssertionError(f"{backend} allocated {pool_bytes} pool bytes, expected {expected}")
    for i, row in enumerate(rows):
        engine.submit(str(i), row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    first = engine.step()
    live = engine.info()
    if (live.active != len(rows) or live.waiting or live.resident_bytes
            or live.used_kv_bytes != sum(widths) * unit):
        raise AssertionError("All prompts must be fully admitted before timing")

    if cuda:
        torch.cuda.synchronize(device)
        ready = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    if measure:
        start = perf_counter()
    batches = [engine.step() for _ in range(steps)]
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = (perf_counter() - start) * 1000 if measure else None
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)

    end = engine.info()
    if (not engine.idle or end.completed != len(rows) or end.cancelled or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes):
        raise AssertionError("Expected every request to retire at the end of decode")
    return {
        "decode_ms": elapsed,
        "live_bytes": ready - base if cuda else None,
        "incremental_peak_bytes": peak - ready if cuda else None,
        "total_peak_bytes": peak - base if cuda else None,
        "allocated_kv_bytes": pool_bytes if backend != "packed" else live.active_kv_bytes,
        "pool_bytes": pool_bytes, "active_kv_bytes": live.active_kv_bytes,
        "used_kv_bytes": live.used_kv_bytes, "resident_bytes": live.resident_bytes,
        "generated_tokens": len(rows) * (steps + 1), "decode_tokens": len(rows) * steps,
        "requests": _requests([first, *batches], widths, steps),
    }


def _check(sample, reference):
    difference = 0.
    for name, actual in sample["requests"].items():
        expected = reference["requests"][name]
        if actual["tokens"] != expected["tokens"]:
            raise AssertionError(f"Greedy tokens differ from packed decode for request {name}")
        scores = torch.tensor(actual["logprobs"], dtype=torch.float32)
        target = torch.tensor(expected["logprobs"], dtype=torch.float32)
        torch.testing.assert_close(scores, target, atol=3e-5, rtol=3e-5,
                                   msg=lambda msg: f"Logprobs differ for request {name}\n{msg}")
        difference = max(difference, float((scores - target).abs().max()))
    return difference


def _summary(backend, samples, steps):
    def peak(key):
        return max((s[key] for s in samples if s[key] is not None), default=None)

    elapsed = median(s["decode_ms"] for s in samples)
    return {
        "decode_backend": backend, "median_decode_ms": elapsed, "median_step_ms": elapsed / steps,
        "peak_incremental_bytes": peak("incremental_peak_bytes"),
        "peak_total_bytes": peak("total_peak_bytes"),
        "samples": samples,
    }


@torch.no_grad()
def benchmark_paged_continuous(
    family="llama4", *, device="cpu", lengths=(20, 31, 45), steps=4, page_size=16, repeats=3, seed=314,
):
    """Validate one warmup per policy, then alternate fresh engines on the same FP32 model."""
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if (not isinstance(lengths, (list, tuple)) or len(lengths) < 2
            or any(type(x) is not int or not 1 <= x <= 4096 for x in lengths)):
        raise ValueError("Expected at least two positive question lengths up to 4096")
    if any(type(x) is not int or x < 1 for x in (steps, page_size, repeats)):
        raise ValueError("Expected positive integer steps, page size and repeats")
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

    model, rows, widths, limits = _prepare(family, seed, lengths, steps, page_size, device)
    backends = {"packed": "packed", "paged": "paged_cuda" if device.type == "cuda" else "paged"}

    def replay(name, *, measure):
        return _trace(model, rows, widths, limits, backend=backends[name], steps=steps,
                      page_size=page_size, measure=measure)

    reference = replay("packed", measure=False)
    errors = {"packed": 0., "paged": _check(replay("paged", measure=False), reference)}
    samples = {name: [] for name in backends}
    order = list(backends)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], _check(sample, reference))
            samples[name].append(sample)
        order.reverse()
    return {
        "schema": "coai.paged_continuous.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_lengths": list(lengths), "prompt_lengths": widths, "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {name: _summary(backends[name], items, steps) for name, items in samples.items()},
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
        result = benchmark_paged_continuous(**args)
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
