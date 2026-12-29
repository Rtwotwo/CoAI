"""Operator accuracy, training losses and optimization.

Modules
-------
distillation_benchmark
    Measure exact dense and tiled on-policy distillation from two model heads.
loss_benchmark
    Choose a language-head loss using measured training time and allocation peaks.
muon_benchmark
    Compare FP32 Muon and NorMuon steps with a fixed gradient and FP64 oracle.
router_benchmark
    Measure top-k balancing loss and gradients on identical FP32 score matrices.
sigreg_benchmark
    Compare SIGReg training loss and feature gradients on a fixed random sketch.
training_benchmark
    Shared correctness gates and measurement boundaries for training losses.
"""

__all__ = [
    "DistillationBenchmarkConfig",
    "LossBenchmarkConfig",
    "MuonBenchmarkConfig",
    "RouterBenchmarkConfig",
    "SIGRegBenchmarkConfig",
    "benchmark_distillation",
    "benchmark_loss",
    "benchmark_muon",
    "benchmark_router",
    "benchmark_sigreg",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
