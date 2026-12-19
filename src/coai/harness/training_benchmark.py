"""Shared correctness gates and measurement boundaries for training losses.

https://pytorch.org/docs/stable/notes/cuda.html#memory-management
"""

from statistics import median
from time import perf_counter

import torch


def measure_steps(config, device, prepare, operation):
    """Time independent trials with caller-controlled setup outside the clock.

    Return the last operation's result, timing and allocation statistics,
    and whether the observed peak fits the requested budget. Release the
    previous result before establishing the next baseline. CUDA trials use
    synchronized wall time, including Python and launch overhead.
    """
    result = None
    cuda = device.type == "cuda"
    durations, peaks = [], []
    for step in range(config.warmup + config.repeats):
        result = None
        prepare()
        if cuda:
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        result = operation()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = 1000 * (perf_counter() - start)
        if step >= config.warmup:
            durations.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
    peak = max(peaks) if cuda else None
    feasible = config.budget_bytes is None or peak <= config.budget_bytes
    return result, {"peak_bytes": peak, "elapsed_ms": durations, "median_ms": median(durations)}, feasible


def measure_training_loss(config, inputs, objective, check, *, tokens):
    """Measure a full forward and backward with resident leaf tensors.

    Reset leaf gradients before each measurement. CUDA peak deltas include
    output gradients and temporaries, but exclude preallocated input buffers.
    Synchronize the whole selected device. Callers should use a quiet device.
    Run correctness checks outside the timed region against the last result.
    """
    def prepare():
        for tensor in inputs:
            tensor.grad = None

    def operation():
        loss = objective()
        loss.backward()
        return loss

    result, stats, feasible = measure_steps(config, inputs[0].device, prepare, operation)
    value = result.detach()
    passed, errors = check(value, tuple(tensor.grad for tensor in inputs))
    return {
        "status": "ok" if passed else "mismatch",
        "eligible": passed and feasible,
        "loss": value.item() if value.isfinite() else None,
        "checks": errors,
        **stats,
        "tokens_per_second": 1000 * tokens / stats["median_ms"],
    }


def fastest_eligible(results, *, options=("method", "tile")):
    """Never recommend a failed, skipped or over-budget measurement."""
    valid = [r for r in results if r["status"] == "ok" and r["eligible"]]
    if not valid:
        return None
    winner = min(valid, key=lambda r: r["median_ms"])
    return {k: winner[k] for k in (*options, "median_ms", "peak_bytes")}
