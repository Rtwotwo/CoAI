"""Shared correctness gates and measurement boundaries for training losses.

https://pytorch.org/docs/stable/notes/cuda.html#memory-management
"""

from statistics import median
from time import perf_counter

import torch


def measure_training_loss(config, inputs, objective, check, *, tokens):
    """Measure a full forward and backward with resident leaf tensors.

    Reset leaf gradients before each measurement. CUDA peak deltas include
    output gradients and temporaries, but exclude preallocated input buffers.
    Synchronize the whole selected device. Callers should use a quiet device.
    Run correctness checks outside the timed region against the last result.
    """
    device = inputs[0].device
    cuda = device.type == "cuda"
    durations, peaks = [], []
    for step in range(config.warmup + config.repeats):
        for tensor in inputs:
            tensor.grad = None
        if cuda:
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        loss = objective()
        loss.backward()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = 1000 * (perf_counter() - start)
        if step >= config.warmup:
            durations.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        if step == config.warmup + config.repeats - 1:
            value = loss.detach()
        del loss
    passed, errors = check(value, tuple(tensor.grad for tensor in inputs))
    peak = max(peaks) if cuda else None
    feasible = config.budget_bytes is None or peak <= config.budget_bytes
    latency = median(durations)
    return {
        "status": "ok" if passed else "mismatch",
        "eligible": passed and feasible,
        "loss": value.item() if value.isfinite() else None,
        "checks": errors,
        "peak_bytes": peak,
        "elapsed_ms": durations,
        "median_ms": latency,
        "tokens_per_second": 1000 * tokens / latency,
    }


def fastest_eligible(results):
    """Never recommend a failed, skipped or over-budget measurement."""
    valid = [r for r in results if r["status"] == "ok" and r["eligible"]]
    if not valid:
        return None
    winner = min(valid, key=lambda r: r["median_ms"])
    return {k: winner[k] for k in ("method", "tile", "median_ms", "peak_bytes")}
