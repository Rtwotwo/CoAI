"""Choose evictable prefix leaves under global and per-namespace byte limits.

The default recency list keeps the original O(1) promotion and removal
path. Alternative policies use an indexed heap, with one live entry per
candidate. A discarded key must never keep an evicted KV allocation alive,
even when another branch remains hot for hours.

References
----------
https://arxiv.org/abs/2312.07104
https://arxiv.org/abs/2510.15152
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/evict_policy.py
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal


EvictionPolicy = Literal["lru", "fifo", "lfu", "tlru"]
Rank = tuple[int, ...]


class RecencyQueue:
    """Track a single order for ordinary LRU, including feature and tile keys."""

    def __init__(self):
        self._keys = OrderedDict()

    def __len__(self):
        return len(self._keys)

    def touch(self, key, rank: Rank | None = None) -> None:
        self._keys[key] = None
        self._keys.move_to_end(key)

    def discard(self, key) -> None:
        self._keys.pop(key, None)

    def first(self):
        return next(iter(self._keys))

    def clear(self) -> None:
        self._keys.clear()


class RankedQueue:
    """Index a min-heap by identity for arbitrary removal and priority changes.

    Scores are immutable snapshots. The same node can have a different
    array offset in the global and local queues. Neither queue retains
    stale versions. Removing the final child can expose an old parent
    whose rank precedes every remaining leaf.
    """

    def __init__(self):
        self._heap: list[tuple[Rank, object]] = []
        self._index: dict[object, int] = {}

    def __len__(self):
        return len(self._heap)

    def first(self):
        return self._heap[0][1]

    def clear(self) -> None:
        self._heap.clear()
        self._index.clear()

    def touch(self, key, rank: Rank) -> None:
        """Insert or update one candidate in O(log n) worst-case time."""
        if rank is None:
            raise ValueError("Ranked eviction requires a priority")
        slot = self._index.get(key)
        if slot is None:
            slot = len(self._heap)
            self._heap.append((rank, key))
            self._index[key] = slot
        else:
            if self._heap[slot][0] == rank:
                return
            self._heap[slot] = (rank, key)
        self._repair(slot)

    def discard(self, key) -> None:
        """Remove a candidate when pinned, expanded, evicted or invalidated."""
        slot = self._index.pop(key, None)
        if slot is None:
            return
        last = self._heap.pop()
        if slot < len(self._heap):
            self._heap[slot] = last
            self._index[last[1]] = slot
            self._repair(slot)

    def _repair(self, slot: int) -> None:
        # Compare only ranks. Python tensor-bearing keys need no ordering.
        heap = self._heap
        entry = heap[slot]
        origin = slot
        while slot:
            parent = (slot - 1) // 2
            if heap[parent][0] <= entry[0]:
                break
            heap[slot] = heap[parent]
            self._index[heap[slot][1]] = slot
            slot = parent

        if slot == origin:
            while (left := 2 * slot + 1) < len(heap):
                right = left + 1
                child = right if right < len(heap) and heap[right][0] < heap[left][0] else left
                if entry[0] <= heap[child][0]:
                    break
                heap[slot] = heap[child]
                self._index[heap[slot][1]] = slot
                slot = child

        heap[slot] = entry
        self._index[entry[1]] = slot


@dataclass(slots=True)
class Access:
    """Per-edge statistics retained while a node is internal or pinned."""

    created: int
    last: int
    history: int
    hits: int = 0


class LeafPolicy:
    """Rank decoder boundaries using logical request order and token counts.

    All operations run under the owning prefix store's lock. Accesses are
    logical row visits, including shared edges found during collective
    insertion. Initial publication does not count as a repeated visit.
    A policy is shared by the two queue levels so each uses the same
    clock. No policy may evict an ancestor with resident children.
    """

    def __init__(self, name: EvictionPolicy, threshold: int | None, estimate: int):
        if not isinstance(name, str) or name not in ("lru", "fifo", "lfu", "tlru"):
            raise ValueError("eviction_policy must be lru, fifo, lfu or tlru")
        if type(estimate) is not int or estimate < 0:
            raise ValueError("next_prompt_tokens must be a nonnegative integer")
        if name == "tlru":
            if type(threshold) is not int or threshold < 0:
                raise ValueError("tlru requires a nonnegative integer tail_threshold_tokens")
        elif threshold is not None or estimate:
            raise ValueError("Tail estimates require eviction_policy='tlru'")
        self.name = name
        self.threshold = threshold or 0
        self.estimate = estimate
        self.queue_type = RecencyQueue if name == "lru" else RankedQueue
        self._tick = 0

    def insert(self, history: int) -> Access | None:
        """Record the complete request depth even if only a prefix can fit."""
        if self.name == "lru":
            return None
        self._tick += 1
        return Access(self._tick, self._tick, history)

    def visit(self, path, history: int) -> None:
        """Remember shared ancestors before a leaf becomes a branch or vice versa."""
        if self.name in ("lru", "fifo") or not path:
            return
        self._tick += 1
        for node in path:
            entry = node.access
            entry.last = self._tick
            entry.hits += 1
            entry.history = max(entry.history, history)

    def rank(self, node) -> Rank | None:
        """Return a deterministic eviction order. Smaller ranks depart first."""
        entry = node.access
        if entry is None:
            return None
        if self.name == "fifo":
            return (entry.created,)
        if self.name == "lfu":
            return entry.hits, entry.last, entry.created

        # A whole edge is dispensable only when its parent still covers
        # the required prefix. Use fused tokens, not bytes, padded slots
        # or rotary time. The high-water mark must survive a partial trim.
        # For shared ancestors the longest observed continuation wins.
        required = max(0, entry.history + self.estimate - self.threshold)
        remaining = node.parent.stop if node.parent is not None else 0
        return int(remaining < required), entry.last, entry.created
