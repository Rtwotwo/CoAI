"""Reuse independent vision projections when the surrounding text changes.

The key follows the content-aware media keys in vLLM
https://docs.vllm.ai/en/latest/design/prefix_caching/
The two-level separation is important for bidirectional prompts. A projected
image is independent of text, whereas the first language block can already
depend on every word in the question. Only store pre-fusion vision features.
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor

from .budget import NamespaceBudget
from .plan import block_identity
from .profiling import phase
from .streams import Publication, publishing


@dataclass(frozen=True)
class ProjectedInput:
    """Short-lived view of one image in the model's processed representation."""

    pixels: Tensor
    grid: tuple[int, ...]
    identity: bytes

    @classmethod
    def image(cls, pixels: Tensor, grid: tuple[int, ...]):
        """Include the grid even when two different layouts have identical bytes."""
        return cls(pixels, grid, block_identity([], kind="projection", grid=grid, pixels=pixels))


@dataclass(frozen=True)
class FeatureCacheInfo:
    """Cumulative per-image counts and current retained tensor payload.

    hits counts resident entries and coalesced counts extra occurrences of
    the same missing image within a single projection call. Misses count
    actual encoded images, including images too large for the store.
    """

    images: int
    tensor_bytes: int
    max_bytes: int
    hits: int
    coalesced: int
    misses: int
    evictions: int
    bypasses: int


@dataclass(frozen=True)
class TileCacheInfo:
    """Projected tile counts, separate from whole-image hits and decoder KV.

    A tile is one complete encoder input, including the overview. Each
    entry owns a projected patch matrix before any spatial rearrangement,
    unpadding or newline insertion. Counters survive explicit invalidation.
    """

    tiles: int = 0
    tensor_bytes: int = 0
    max_bytes: int = 0
    hits: int = 0
    coalesced: int = 0
    misses: int = 0
    evictions: int = 0
    bypasses: int = 0

    @classmethod
    def from_store(cls, store):
        if store is None:
            return cls()
        info = store.info()
        return cls(info.images, info.tensor_bytes, info.max_bytes, info.hits,
                   info.coalesced, info.misses, info.evictions, info.bypasses)


class ProjectionStore:
    """A private LRU owned and synchronized by one MultimodalPrefixCache.

    The parent store supplies namespace isolation, model revision tracking
    and a shared lock around lookup, vision computation, and KV installation.
    It must clear this store whenever the corresponding model changes.
    Entries own independent compact storage. Neither a request tensor nor
    a slice into an entire batch allocation may be retained by the LRU.
    """

    def __init__(self, max_bytes: int, namespace_bytes: int | None = None, *, label="max_namespace_feature_bytes"):
        self._budget = NamespaceBudget(max_bytes, namespace_bytes, label)
        self._limit = max_bytes
        self._entries: OrderedDict[tuple[str, bytes], Tensor] = OrderedDict()
        self._ready: dict[tuple[str, bytes], Publication] = {}
        self._bytes = 0
        self._hits = self._coalesced = self._misses = self._evictions = self._bypasses = 0

    def info(self) -> FeatureCacheInfo:
        return FeatureCacheInfo(len(self._entries), self._bytes, self._limit, self._hits,
                                self._coalesced, self._misses, self._evictions, self._bypasses)

    def namespace_usage(self, namespace):
        return self._budget.usage(namespace)

    def clear(self, namespace: str | None):
        self._budget.clear(namespace)
        if namespace is None:
            self._entries.clear()
            self._ready.clear()
            self._bytes = 0
        else:
            for key in [key for key in self._entries if key[0] == namespace]:
                tensor = self._entries.pop(key)
                self._ready.pop(key, None)
                self._bytes -= tensor.numel() * tensor.element_size()

    def _insert(self, key, tensor, ready):
        size = tensor.numel() * tensor.element_size()
        if size > self._budget.limit:
            self._bypasses += 1
            return
        while True:
            victim = self._budget.local_victim(key[0], size)
            if victim is None:
                if self._bytes + size <= self._limit:
                    break
                victim = next(iter(self._entries))
            oldest = self._entries.pop(victim)
            self._ready.pop(victim, None)
            released = oldest.numel() * oldest.element_size()
            self._budget.discard_candidate(victim[0], victim)
            self._budget.release(victim[0], released)
            self._bytes -= released
            self._evictions += 1
        self._entries[key] = tensor.detach().clone(memory_format=torch.contiguous_format)
        if ready is not None:
            self._ready[key] = ready
        self._budget.charge(key[0], size)
        self._budget.touch(key[0], key)
        self._bytes += size

    def touch(self, namespace: str, identity: bytes) -> None:
        """Refresh one resident projection consumed indirectly through KV.

        A matching decoder block can elide the projection lookup. Keep that
        tile newer than obsolete neighbors before admitting replacements.
        This does not transfer a tensor or count as a projection hit.
        """
        key = (namespace, identity)
        if key in self._entries:
            self._entries.move_to_end(key)
            self._budget.touch(namespace, key)

    def project(
        self,
        namespace: str,
        images: Sequence[ProjectedInput],
        encode: Callable[[list[ProjectedInput]], Sequence[Tensor]],
        *, phase_name: str = "vision",
    ) -> Tensor:
        """Project each missing image once and gather in request order.

        The callback receives only unique misses and returns one [tokens,
        hidden] tensor per input. Keep local references until assembly so
        the current batch can safely exceed the entire persistent budget.
        """
        # Even a single occurrence gets its own mutable output allocation.
        return torch.cat(self._resolve(namespace, images, encode, phase_name=phase_name), dim=0)

    def _resolve(self, namespace, images, encode, *, phase_name="vision"):
        """Borrow read-only matrices in occurrence order for immediate assembly.

        The owner keeps the stream and lock until assembly finishes. Returning
        references internally lets ragged requests avoid a batch-sized copy
        before gathering their own spans. Never expose these aliases publicly.
        """
        if not images:
            raise ValueError("Expected at least one processed image")
        keys = [(namespace, image.identity) for image in images]
        resolved = {}
        missing = {}
        hits = coalesced = 0
        readers = {}
        for key, item in zip(keys, images, strict=True):
            if key in self._entries:
                resolved[key] = self._entries[key]
                # The same batch of projections shares a single producer
                # event. Register each allocation even when a later miss
                # evicts it before the final concatenation is submitted.
                ready = self._ready.get(key)
                if ready is not None:
                    if ready not in readers:
                        readers[ready] = ready.reader()
                    if readers[ready] is not None:
                        resolved[key].record_stream(readers[ready])
                self._entries.move_to_end(key)
                self._budget.touch(namespace, key)
                hits += 1
            elif key in missing:
                coalesced += 1
            else:
                missing[key] = item
        if missing:
            with phase(phase_name):
                outputs = tuple(encode(list(missing.values())))
            if len(outputs) != len(missing) or any(
                not isinstance(x, Tensor) or x.ndim != 2 or not x.numel() or not x.is_floating_point()
                for x in outputs
            ):
                raise ValueError("Vision projection must return one nonempty matrix per missing image")
            if any(value.device != outputs[0].device for value in outputs):
                raise ValueError("A projection batch must reside on one device")
            with publishing(outputs[0]) as ready:
                for key, value in zip(missing, outputs, strict=True):
                    resolved[key] = value
                    self._insert(key, value, ready)
        self._hits += hits
        self._misses += len(missing)
        self._coalesced += coalesced
        return tuple(resolved[key] for key in keys)
