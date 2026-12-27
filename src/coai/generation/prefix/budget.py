"""Resident payload and namespace-local victims for a shared prefix store.

References
----------
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://arxiv.org/abs/2312.07104

A namespace separates lookup keys. That alone does not stop an unrelated
request from filling the store. CoAI can also cap each namespace's share
of a physical store. This is a ceiling, with no preallocated reservation.
The global order applies whenever the global budget is stricter.
"""

from dataclasses import dataclass

from .eviction import Rank, RankedQueue, RecencyQueue


@dataclass(frozen=True)
class NamespaceInfo:
    """Current tensor payloads for one namespace, excluding issued snapshots."""

    blocks: int
    kv_bytes: int
    features: int
    feature_bytes: int
    tiles: int
    tile_bytes: int

    @property
    def tensor_bytes(self) -> int:
        """Sum attention, recurrent, boundary, projected media and tile bytes."""
        return self.kv_bytes + self.feature_bytes + self.tile_bytes


class NamespaceBudget:
    """Index namespace charges and, when needed, their evictable entries.

    The parent store owns both the global queue and the lock. Only leaf
    nodes are eviction candidates in a decoder trie, while every item
    in a projection cache is a candidate. A pinned node stays charged
    even while absent from the eviction queue. Local victim selection
    takes constant time without scanning another tenant's hot entries.
    """

    def __init__(self, limit: int, ceiling: int | None, name: str, *, queue_type=RecencyQueue):
        if ceiling is not None and (type(ceiling) is not int or not 0 <= ceiling <= limit):
            raise ValueError(f"{name} must be an integer between zero and the global budget")
        self.limit = limit if ceiling is None else ceiling
        self._indexed = self.limit < limit
        self._charges: dict[str, tuple[int, int]] = {}
        self._queue_type = queue_type
        self._candidates: dict[str, RecencyQueue | RankedQueue] = {}

    def usage(self, namespace: str) -> tuple[int, int]:
        """Return (resident entries, payload bytes) without registering a reader."""
        return self._charges.get(namespace, (0, 0))

    def charge(self, namespace: str, size: int) -> None:
        count, total = self.usage(namespace)
        self._charges[namespace] = count + 1, total + size

    def release(self, namespace: str, size: int) -> None:
        count, total = self._charges[namespace]
        if count == 1:
            del self._charges[namespace]
        else:
            self._charges[namespace] = count - 1, total - size

    def touch(self, namespace: str, key, rank: Rank | None = None) -> None:
        """Refresh a local candidate with exactly the global eviction rank."""
        if self._indexed:
            order = self._candidates.get(namespace)
            if order is None:
                order = self._candidates[namespace] = self._queue_type()
            order.touch(key, rank)

    def discard_candidate(self, namespace: str, key) -> None:
        """Remove an evicted item or an edge that is no longer a leaf."""
        if self._indexed:
            order = self._candidates.get(namespace)
            if order is not None:
                order.discard(key)
                if not order:
                    del self._candidates[namespace]

    def local_victim(self, namespace: str, incoming: int):
        """Prefer local eviction whenever a request exceeds its own ceiling."""
        if self._indexed and self.usage(namespace)[1] + incoming > self.limit:
            return self._candidates[namespace].first()
        return None

    def clear(self, namespace: str | None) -> None:
        if namespace is None:
            self._charges.clear()
            self._candidates.clear()
        else:
            self._charges.pop(namespace, None)
            self._candidates.pop(namespace, None)
