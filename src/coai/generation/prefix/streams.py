"""Order immutable cache writes and protect their storage on CUDA readers.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html
https://docs.pytorch.org/docs/stable/generated/torch.cuda.Stream.html

A Python lock protects the host index, not queued GPU copies. A publication
covers one group of writes on a single device stream. Only readers of that
group insert a wait. The allocator also needs to know about each reader,
because eviction can drop the last reference before a copy finishes.
"""

from contextlib import contextmanager

import torch
from torch import Tensor


class Publication:
    """One producer event shared by immutable allocations written together.

    Never re-record an event after publishing it. A retained prefix may
    still have readers when another branch replaces its storage.
    """

    __slots__ = ("_producer", "_event")

    def __init__(self, reference: Tensor):
        self._producer = torch.cuda.current_stream(reference.device)
        self._event = None

    def seal(self) -> None:
        """Publish all writes queued so far without waiting on the host."""
        if self._event is not None:
            raise RuntimeError("A cache publication cannot be reused")
        self._event = self._producer.record_event()

    def reader(self) -> torch.cuda.Stream | None:
        """Order work on the calling stream, returning it for lifetime tracking."""
        if self._event is None:
            raise RuntimeError("Attempted to read an incomplete cache publication")
        stream = torch.cuda.current_stream(self._producer.device)
        if stream == self._producer:
            return None
        stream.wait_event(self._event)
        return stream


def published(reference: Tensor) -> Publication | None:
    """Capture the current writer after its last copy. CPU needs no event."""
    if not reference.is_cuda:
        return None
    ready = Publication(reference)
    ready.seal()
    return ready


@contextmanager
def publishing(reference: Tensor):
    """Share one event across an insertion, even if only a subset fits.

    The calling cache holds its lock until this context exits. An exception
    in a later allocation must still publish earlier successful inserts.
    A failed event recording leaves an unreadable publication.
    """
    ready = Publication(reference) if reference.is_cuda else None
    try:
        yield ready
    finally:
        if ready is not None:
            ready.seal()
