"""Language model evaluation and recurrent depth.

Modules
-------
long_context
    Check causal scoring, chunked prefill and decoder state growth on local IDs.
huginn
    Replay a Huginn trajectory at multiple depths under identical latent noise.
expert_decode
    Compare eager and CUDA requests for the complete Llama 4 top-1 MoE forward.
loop_training
    End-to-end FP32 training comparison for two depth-recurrent decoders.
responses
    Evaluate hosted text generation without exposing a local model interface.
denoising_benchmark
    Benchmark masked diffusion heads with fixed corruption and a CPU FP64 oracle.
"""

__all__ = [
    "DenoisingBenchmarkConfig",
    "DepthReplay",
    "LongContextHarness",
    "ResponsesHarness",
    "TextCase",
    "TextResult",
    "benchmark_denoising",
    "benchmark_expert_decode",
    "benchmark_long_context",
    "benchmark_loop_training",
    "replay_huginn",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
