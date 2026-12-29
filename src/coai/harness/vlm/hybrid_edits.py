"""Generate reproducible edits and measure the payload of a hybrid state copy.

A recurrent decoder has one matrix and one convolution window per
linear layer. Checkpoint writes copy these tensors to contiguous storage.
Restoring a row reads just the terminal set. The copy probe below uses
real decoder shapes and dtypes. It runs separately from the timed turns.

https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
https://docs.pytorch.org/docs/stable/benchmark_utils.html
"""

from statistics import median
from time import perf_counter_ns

import torch


def burst_offsets(length, block_size):
    """Edit near the middle and on both sides of the last full block boundary."""
    boundary = ((length - 1) // block_size) * block_size
    return {"middle": length // 2, "before": boundary - 1, "after": boundary}


def add_edits(rows, offsets):
    """Generate independent revisions sharing the same normalized media."""
    source, other = rows["original"]
    for name, position in offsets.items():
        text = list(source[0])
        text[position] = 32 + (text[position] - 32 + 1) % 64
        rows[name] = [[text, *source[1:]], other]


def edit_turns(turns):
    """Keep the cold and repeat pair, then stress junctions before the media edits."""
    return (
        *turns[:2],
        ("a", "middle"), ("a", "original"), ("a", "before"),
        ("a", "after"), ("a", "before"), ("a", "original"),
        *turns[2:],
    )


def measure_state_copies(cache, *, samples=7, iterations=32):
    """Time an isolated write or restore of one row, including clone allocation.

    Synchronize at loop boundaries on CUDA. Release each temporary
    snapshot before the next copy. Repeated use of the same tensors
    exercises a warm allocator. These wall-clock samples cannot be
    subtracted from end-to-end service latency to estimate kernel time.
    """
    values = tuple(
        value for layer in cache.kv.layers if "memory" in layer for value in layer.values()
    )
    if not values or cache.key_mask.size(0) != 1:
        raise ValueError("A recurrent singleton decoder history is required")
    device = values[0].device

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def write():
        return tuple(t.clone(memory_format=torch.contiguous_format) for t in values)

    snapshot = write()

    def restore():
        return tuple(t.clone() for t in snapshot)

    for original, result in zip(values, restore(), strict=True):
        torch.testing.assert_close(result, original, rtol=0., atol=0.)
        if result.numel() and result.data_ptr() == original.data_ptr():
            raise AssertionError("A copied recurrent state still aliases its source")
    samples_us = {"write": [], "restore": []}
    order = [("write", write), ("restore", restore)]
    for _ in range(samples):
        for mode, operation in order:
            synchronize()
            start = perf_counter_ns()
            for _ in range(iterations):
                deltas = operation()
                del deltas
            synchronize()
            samples_us[mode].append((perf_counter_ns() - start) / (1000 * iterations))
        order.reverse()

    return {
        "bytes_per_copy": sum(t.numel() * t.element_size() for t in values),
        "tensors": [{"shape": list(t.shape), "dtype": str(t.dtype), "bytes": t.numel() * t.element_size()}
                    for t in values],
        "iterations": iterations, "samples_us": samples_us,
        "median_us": {name: median(times) for name, times in samples_us.items()},
    }
