"""Request-local, reference-counted page tables for decoder-only inference."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..models import CausalLM
from ..nn.paged import PagedLayerCache


@dataclass(frozen=True)
class _Request:
    length: int
    pages: tuple[int, ...]
    metadata: tuple[dict[str, Tensor], ...]


class PagedDecoder:
    """Share full prefix pages across requests and copy shared tails on first write.

    This reference accepts dense rotary and NoPE layers with a fixed KV layout.
    One physical page contains a slice of every logical layer, including tied
    loop iterations. Calls are serialized by the caller; no thread safety or
    asynchronous multi-request scheduling is provided.
    """

    def __init__(self, model: CausalLM, *, page_size: int = 16, capacity: int = 128, backend="torch"):
        config = model.config
        if backend not in ("torch", "cuda") or (backend == "cuda" and not model.embedding.weight.is_cuda):
            raise ValueError("Use torch or select cuda with a CUDA model")
        self.backend = backend
        if min(capacity, page_size) < 1:
            raise ValueError("Page size and capacity must be positive")
        if any(pattern not in ("dense", "nope") for pattern in config.patterns):
            raise ValueError("PagedDecoder supports dense and nope layers only")
        if model.training:
            raise ValueError("Use model.eval() before creating an inference pool")
        self.model, self.page_size = model, page_size
        layers = config.layers * config.depth_steps * config.attention_steps
        kv_heads = config.kv_heads or config.heads
        self.storage = model.embedding.weight.new_empty(
            layers, capacity, 2, kv_heads, page_size, config.dim // config.heads
        )
        self._references = [0] * capacity
        self._free = list(reversed(range(capacity)))
        self._requests: dict[str, _Request] = {}

    @property
    def free_pages(self) -> int:
        return len(self._free)

    @property
    def reserved_bytes(self) -> int:
        """Physical backing allocation, including unused pages."""
        return self.storage.numel() * self.storage.element_size()

    @property
    def live_bytes(self) -> int:
        """Count shared pages once, including unused space in partial tails."""
        capacity = len(self._references)
        return (capacity - self.free_pages) * (self.reserved_bytes // capacity)

    def length(self, request: str) -> int:
        return self._requests[request].length

    def fork(self, source: str, target: str) -> None:
        """Branch an existing prefix without copying any KV tensors."""
        if not target or target in self._requests:
            raise ValueError("The destination request must be new")
        prefix = self._requests[source]
        for page in prefix.pages:
            self._references[page] += 1
        self._requests[target] = prefix

    def _drop(self, page: int) -> None:
        self._references[page] -= 1
        if self._references[page] == 0:
            self._free.append(page)

    def release(self, request: str) -> None:
        """Release references; pages return to the pool after the last reader exits."""
        for page in self._requests.pop(request).pages:
            self._drop(page)

    @torch.no_grad()
    def append(self, request: str, tokens: Tensor) -> Tensor:
        """Append [1, new_tokens] and return logits for every new position.

        Capacity is checked before any writes. A failed forward leaves the
        visible length and existing page references untouched. Writes beyond
        an exclusive partial tail's old length remain invisible until replaced.
        """
        if not request or tokens.ndim != 2 or tokens.size(0) != 1 or not tokens.size(1):
            raise ValueError("A nonempty request ID and [1, time] token IDs are required")
        if self.model.training or tokens.device != self.storage.device:
            raise ValueError("The model must stay in evaluation mode on the pool device")
        layers = self.storage.size(0)
        before = self._requests.get(request, _Request(0, (), tuple({} for _ in range(layers))))
        length = before.length + tokens.size(1)
        pages = list(before.pages)
        shared = bool(before.length % self.page_size and self._references[pages[-1]] > 1)
        needed = (length + self.page_size - 1) // self.page_size - len(pages) + int(shared)
        if needed > self.free_pages:
            raise MemoryError(f"Need {needed} additional pages, only {self.free_pages} available")
        reserved = [self._free.pop() for _ in range(needed)]
        try:
            if shared:
                self.storage[:, reserved[0]].copy_(self.storage[:, pages[-1]])
                pages[-1] = reserved[0]
            pages.extend(reserved[int(shared):])
            table = tuple(pages)
            caches = [
                PagedLayerCache(before.metadata[index], before.length, self.storage[index], table, self.backend)
                for index in range(layers)
            ]
            embedded = self.model.embed_tokens(tokens, caches[0])
            hidden = self.model.encode_embeddings(embedded, caches)
            logits = self.model.output(hidden)
            updated = _Request(length, table, tuple(cache.current for cache in caches))
        except BaseException:
            self._free.extend(reversed(reserved))
            raise
        if shared:
            self._drop(before.pages[-1])
        for page in reserved:
            self._references[page] = 1
        self._requests[request] = updated
        return logits
