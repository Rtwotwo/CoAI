"""Live streams, duplex replay and stream adapters.

Modules
-------
duplex
    Numerical replay of two simultaneous codec streams on the Moshi decoder clock.
live
    Paired, local full-duplex vision-to-text replay across CoAI families.
stream_adapters
    Adapt native CoAI decoders to interruptible visual and text streams.
"""

__all__ = [
    "DuplexReplay",
    "LiveResult",
    "LiveTrace",
    "LocalStreamAdapter",
    "StreamPlugin",
    "StreamRegistry",
    "benchmark_live",
    "replay_duplex",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
