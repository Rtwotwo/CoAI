"""Opt-in, exclusive wall-clock accounting for a multimodal prefix request.

CUDA launches are asynchronous. Synchronizing at phase transitions makes
the attribution easier to interpret, but changes the schedule. Always time
an uninstrumented request separately for throughput or latency comparisons.

https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
https://docs.pytorch.org/docs/stable/benchmark_utils.html
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter_ns

import torch


_ACTIVE = ContextVar("coai_prefix_trace", default=None)


@dataclass
class PrefixTrace:
    """Exclusive phase costs and invocation counts for one synchronous caller.

    Phases are nested. For example, encoding a missing view is charged to
    vision, not to the surrounding projection lookup. No references to
    model state, user tensors, prompts or cache identities are recorded.
    """

    device: torch.device
    nanoseconds: dict[str, int] = field(default_factory=dict, init=False)
    calls: dict[str, int] = field(default_factory=dict, init=False)
    # Logical tensor payloads consumed by block_identity, grouped by kind.
    # This excludes token lists, small hash headers and storage padding.
    fingerprint_bytes: dict[str, int] = field(default_factory=dict, init=False)
    # New merge outputs at submission, counted separately from snapshots,
    # per-request text, model inputs and the allocator's reserved memory.
    media_assembly_bytes: int = field(default=0, init=False)
    media_assembly_peak: int = field(default=0, init=False)
    _current: str | None = field(default=None, init=False)
    _start: int = field(default=0, init=False)

    def _switch(self, phase, synchronize):
        if synchronize and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = perf_counter_ns()
        if self._current is not None:
            name = self._current
            self.nanoseconds[name] = self.nanoseconds.get(name, 0) + now - self._start
        self._start = now
        self._current = phase

    @contextmanager
    def measure(self, name, synchronize=True):
        """Pause the parent clock and restore it even when the operation fails."""
        parent = self._current
        self._switch(name, synchronize)
        self.calls[name] = self.calls.get(name, 0) + 1
        try:
            yield
        finally:
            self._switch(parent, synchronize)

    @property
    def milliseconds(self):
        return {name: ns / 1e6 for name, ns in self.nanoseconds.items()}

    @property
    def total_ms(self):
        return sum(self.nanoseconds.values()) / 1e6


@contextmanager
def profile_prefix(device):
    """Collect one trace in the current context on the model's device.

    Use a separate idle device for CUDA measurements. Synchronization
    includes outstanding work on other streams. The normal serving path
    never enables the clock or these synchronization barriers.
    """
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Prefix profiling requires CPU or CUDA")
    if _ACTIVE.get() is not None:
        raise RuntimeError("Prefix profiling contexts cannot be nested")
    trace = PrefixTrace(device)
    token = _ACTIVE.set(trace)
    try:
        with trace.measure("request"):
            yield trace
    finally:
        _ACTIVE.reset(token)


def record_fingerprint(kind, tensor):
    """Count actual tensor inputs to the scalar fingerprint routine.

    Track the payload at the hashing boundary. Inferring it from the
    original prompt would count hits and miss repeated scans of one view.
    No tensor data, storage addresses or calculated identities are retained.
    """
    trace = _ACTIVE.get()
    if trace is not None:
        size = tensor.numel() * tensor.element_size()
        trace.fingerprint_bytes[kind] = trace.fingerprint_bytes.get(kind, 0) + size


def record_media_assembly(nbytes: int):
    """Record one completed native media join in the current trace.

    The high-water mark is the largest individual join, not process RSS.
    Keeping only counters ensures tracing does not pin a queue entry.
    """
    trace = _ACTIVE.get()
    if trace is not None:
        trace.media_assembly_bytes += nbytes
        trace.media_assembly_peak = max(trace.media_assembly_peak, nbytes)


def phase(name):
    """Mark a subregion of an existing trace, if enabled."""
    recorder = _ACTIVE.get()
    return nullcontext() if recorder is None else recorder.measure(name)


def measured(name, *, host_only=False):
    """Wrap a stage without binding any global mutable timing state."""
    def decorate(operation):
        @wraps(operation)
        def wrapper(*args, **kwargs):
            recorder = _ACTIVE.get()
            if recorder is None:
                return operation(*args, **kwargs)
            with recorder.measure(name, synchronize=not host_only):
                return operation(*args, **kwargs)
        return wrapper
    return decorate
