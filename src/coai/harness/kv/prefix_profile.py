"""Paired, phase-resolved measurements of a cross-request cache.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html

Repeat the same transition from the same cache state. Time the exact
target without a cache, with packed edges and with separate allocations.
Rotate the order and keep instrumented passes separate from latency samples.
"""

from statistics import median
import time

import torch

from ...generation.prefix import profile_prefix


def _timed(device, operation):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    result = operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - start) / 1e6, result


def _summary(samples):
    return {"milliseconds": samples, "median_ms": median(samples)}


@torch.no_grad()
def profile_transitions(harness, cache, initial, targets, *, namespace, warmup, repeats, separate):
    """Measure a warm tree, a cold tree, changed headers and changed questions.

    Each priming operation is untimed. Reusing a previously measured
    changed question would silently turn a partial hit into an exact hit.
    Compare valid KV, boundary logits and three decoded tokens after
    instrumentation, outside every reported interval.
    """
    from .prefix_benchmark import compare_prefix

    device = initial["input_ids"].device
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected nonnegative warmup and positive repeats")
    if separate is cache:
        raise ValueError("The two layouts need independent cache states")
    for store in (separate, cache):
        if harness.model is not store.model or not store.feature_info().max_bytes:
            raise ValueError("Use an independent projection store bound to the harness model")
        if store.info().blocks or store.feature_info().images:
            raise ValueError("Profiling requires dedicated empty caches")

    def prepare(data, store):
        return harness.prepare(data, prefix_cache=store, namespace=namespace)

    results = {}
    for case, prompt in targets.items():
        def reset(store):
            store.clear(namespace=namespace)
            if case != "cold":
                prepare(initial, store)

        def fresh():
            return harness.prepare(prompt)

        def cached():
            return prepare(prompt, cache)

        def control():
            return prepare(prompt, separate)

        operations = (fresh, cached, control)
        samples = {fn: [] for fn in operations}
        for i in range(warmup + repeats):
            reset(cache)
            reset(separate)
            # Rotate the order to reduce drift due to clock and thermal changes.
            shift = i % len(operations)
            for operation in operations[shift:] + operations[:shift]:
                elapsed, state = _timed(device, operation)
                if i >= warmup:
                    samples[operation].append(elapsed)
                if i == warmup + repeats - 1 and operation is control:
                    reference = state
                del state
        # Separate synchronization barriers perturb the GPU schedule. Do
        # not add phase medians or subtract them from the latency samples.
        traces = []
        for _ in range(repeats):
            reset(cache)
            with profile_prefix(device) as trace:
                state = cached()
            traces.append(trace)
        verification = compare_prefix(harness.model, prompt, state)
        control_check = compare_prefix(harness.model, prompt, reference)
        if (verification["usage"] != control_check["usage"] or cache.info().tensor_bytes != separate.info().tensor_bytes
                or cache.feature_info().tensor_bytes != separate.feature_info().tensor_bytes):
            raise RuntimeError("Storage layouts disagree on retained bytes or reuse")
        if any(t.calls != traces[0].calls for t in traces):
            raise RuntimeError("A profiled transition executed different stages on replay")
        names = sorted(traces[0].calls)
        results[case] = dict(
            verification=verification, slots=state.cache.kv.length,
            issued_kv_bytes=state.cache.kv.nbytes,
            tree_bytes=cache.info().tensor_bytes, projection_bytes=cache.feature_info().tensor_bytes,
            fresh=_summary(samples[fresh]), cached=_summary(samples[cached]),
            separate_kv=_summary(samples[control]), separate_verification=control_check,
            traced_total=_summary([t.total_ms for t in traces]),
            phases={key: dict(calls=traces[0].calls[key],
                              **_summary([t.milliseconds[key] for t in traces])) for key in names},
        )
        cache.clear(namespace=namespace)
        separate.clear(namespace=namespace)
    return results
