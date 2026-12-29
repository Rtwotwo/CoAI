"""KV scheduling, prefill, branch decoding and eviction.

Modules
-------
branch_benchmark
    Measure grouped causal text extensions of complete multimodal prompts.
branch_decode
    Compare shared and replicated caches on identical ragged text decodes.
branch_pages
    Compare compact and paged private KV on the same teacher-forced branches.
continuous
    Compare isolated requests with interleaved multimodal decode and cancellation.
host_planning
    Compare model-device and host prefix planning for packed image edits.
hybrid_benchmark
    Compare hybrid prefix policies under a reproducible, ordered workload.
packed_suffix
    Compare serial and packed direct suffix prefill over a live image prompt.
page_profile
    Profile rebuilt and incremental private page tables on identical branches.
paged_continuous
    Compare packed and paged continuous decode after a single image prefill.
paged_suffix
    Compare restored and direct paged prefill after editing a question.
precision_replay
    Measure margin-gated FP32 replay on fixed visual question and answer histories.
prefill
    Bounded image/text prefill, ordered text outputs and optional continuations.
prefill_benchmark
    Measure image/text admission, prompt latency and KV residency for one burst.
prefill_inputs
    Compatibility exports for the shared multimodal processing functions.
prefill_plan
    Plan rectangular prefill batches from image and text token counts on the host.
prefix_benchmark
    Compare KV reuse and image feature reuse under changed visual questions.
prefix_planning
    Audit explicit ATen transfers separately from wall-clock measurements.
prefix_pressure
    Replay the same interleaved video sessions at bounded cache capacities.
prefix_profile
    Paired, phase-resolved measurements of a cross-request cache.
prefix_streams
    Measure immutable prompt reuse across independent text continuations.
retained
    Compare retained multimodal batches with unpadded reference histories.
session_pressure
    Measure eviction and visible tokens in two local Skydive video sessions.
shared_pages
    Replay identical image prompts with private or shared pages in a fixed KV pool.
shared_prefill
    Compare serial and batched cold prefill with shared image prompt pages.
split_decode
    Measure short-query grouped and paged attention under fixed KV geometry.
"""

__all__ = [
    "HybridAccuracy",
    "HybridBenchmark",
    "HybridMeasurement",
    "HybridRun",
    "PREFILL_FAMILIES",
    "PrefillGroup",
    "PrefillLimits",
    "PrefillReport",
    "PrefillRunner",
    "PrefillTrace",
    "ReplayRequest",
    "RequestTrace",
    "benchmark_continuous",
    "benchmark_host_planning",
    "benchmark_hybrid_cache",
    "benchmark_packed_suffix",
    "benchmark_paged_continuous",
    "benchmark_paged_suffix",
    "benchmark_precision_replay",
    "benchmark_prefix_pressure",
    "benchmark_prefix_streams",
    "benchmark_shared_pages",
    "benchmark_shared_prefill",
    "break_even_repeats",
    "kv_bytes_per_token",
    "plan_prefill",
    "replay_precision",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
