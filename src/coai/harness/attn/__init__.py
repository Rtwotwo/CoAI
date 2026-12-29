"""Attention implementations and numerical checks.

Modules
-------
attention_benchmark
    Reproducible attention prefill and one-token decode measurements.
attention_precision
    Locate numerical differences in LoopVL shared-prefix answer scoring.
mla_benchmark
    Measure one MLA suffix append against a tiled, expanded FP32 oracle.
"""

__all__ = [
    "AttentionBenchmarkConfig",
    "AttentionHarness",
    "MLABenchmarkConfig",
    "benchmark_attention_precision",
    "benchmark_mla",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
