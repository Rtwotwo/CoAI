"""Namespace-scoped immutable prompt pages for continuous multimodal decode.

https://arxiv.org/abs/2309.06180
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/block_pool.py

This engine is single-owner, greedy and stream-ordered. It indexes only
prompt KV. An exact hit borrows full pages and copies at most one partial
page into a private writer. A partial hit restores only a legal model
boundary before evaluating the suffix. Never cut a vision block in half.
"""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
from weakref import WeakValueDictionary

import torch

from ..cache_utils import DecoderCache
from ..kernels.paged_step import PagedStep
from .multimodal import MultimodalCache
from .page_arena import PageArena, PagedSlot
from .prefix.plan import block_identity
from .prefix.store import _layer_views
from .prefill_inputs import collate_prompts


_Key = tuple[str, bytes]


@dataclass(frozen=True)
class PageLayout:
    """Content identities and safe model boundaries, with no device tensors."""

    keys: tuple[_Key, ...]
    stops: tuple[int, ...]
    length: int
    full: int


def _layout(row, namespace, size):
    """Bind every page to its native plan and all preceding pages.

    A media identity includes the model-specific layout and pixel data.
    The entire native block contributes even when a page intersects only
    part of it. This can conservatively miss the final text page if its
    native block also covers edited text. No visual placeholder alone
    can authorize reuse.
    """
    n = row.ids.numel()
    keys, stops = [], []
    parent = b""
    index = 0
    begin = 0
    for start in range(0, n, size):
        end = min(n, start + size)
        digest = sha256(b"coai.prompt-page.v1" + parent + pack("<QQ", start, end))
        stop = 0
        while begin < end:
            block = row.blocks[index]
            if not begin < block.stop <= n:
                raise ValueError("Invalid boundary in the native prefix plan")
            digest.update(pack("<QQQ", begin, block.stop, len(block.identity)))
            digest.update(block.identity)
            if block.stop > end:
                break
            stop = begin = block.stop
            index += 1
        parent = digest.digest()
        keys.append((namespace, parent))
        stops.append(stop)
    if not n or begin != n or index != len(row.blocks):
        raise ValueError("Native prefix blocks must cover the entire prompt")
    return PageLayout(tuple(keys), tuple(stops), n, n // size)


@dataclass(frozen=True)
class SharedPageInfo:
    """Instantaneous physical occupancy followed by cumulative work counters.

    borrowed_pages counts avoided copies across active leases, including
    multiple readers of the same page. Idle pages remain in the pool.
    copied_columns includes written prompt KV and partial-page copies.
    """

    page_size: int
    capacity_pages: int
    logical_pages: int
    active_pages: int
    borrowed_pages: int
    idle_pages: int
    full_hits: int
    partial_hits: int
    cold_forwards: int
    copied_columns: int
    restored_columns: int
    evictions: int


@dataclass
class _Entry:
    """One full page, or a collection of private copies of a short tail."""

    pages: dict[int, None]
    cursor: int | None
    prediction: tuple[int, float] | None = None


class SharedPageArena(PageArena):
    """One page pool for live writers, pinned prompt readers and idle LRU.

    max_kv_bytes sets the fixed pool size. resident_bytes limits pages
    kept *after* the final reader leaves. The idle allowance does not
    subtract from admission capacity. Idle pages can always be evicted.
    """

    def __init__(self, model, budget, page_size, *, backend, resident_bytes, previous=None):
        super().__init__(model, budget, page_size, backend=backend, previous=previous)
        self._max_idle = resident_bytes // self.page_bytes
        self._idle = OrderedDict()
        self._readers: dict[int, int] = {}
        self._keys: dict[int, _Key] = {}
        self._index: dict[_Key, _Entry] = {}
        self._readonly: dict[object, int] = {}
        # Only queued requests and active leases own plans. The weak lookup
        # drops metadata when both leave, even if a queued row was cancelled.
        self._plans = WeakValueDictionary()
        self._pinned: dict[object, PageLayout] = {}
        self._hits = self._partial = self._cold = self._copied = self._restored = self._evictions = 0

    def info(self):
        logical = sum(map(len, self._leases.values()))
        active = len(self._readers)
        return SharedPageInfo(
            self.page_size, self.num_pages, logical, active, logical - active, len(self._idle),
            self._hits, self._partial, self._cold, self._copied, self._restored, self._evictions,
        )

    def plan(self, model, prompt, namespace):
        """Skip device staging when an identical queued or active plan exists.

        The scheduler owns contiguous CPU copies by this point. Include all
        processor fields (including masks and geometry) in the fast lookup.
        A plan hit never grants a page lease. Check the live page table again
        at admission, since eviction or cancellation can happen in between.
        """
        key = namespace, tuple(block_identity([], kind=name, pixels=tensor)
                               for name, tensor in sorted(prompt.items()))
        layout = self._plans.get(key)
        if layout is not None:
            return layout
        inputs = collate_prompts(model.config, (prompt,), device=self._storage.device)
        rows, _ = model.plan_prefix(inputs, self.page_size)
        row, = rows
        layout = _layout(row, namespace, self.page_size)
        self._plans[key] = layout
        return layout

    def admission_cost(self, layout, capacity, seen):
        """Count newly reserved pages once per complete prompt page.

        A partial page always costs one private reservation. Even if an
        idle page is present, the first reader consumes an active slot.
        """
        total = self.columns(capacity) // self.page_size
        for key in layout.keys[:layout.full]:
            entry = self._index.get(key)
            if key in seen or entry is not None and next(iter(entry.pages)) in self._readers:
                total -= 1
            seen.add(key)
        return total

    def _forget(self, page):
        """Destroy the index entry before returning an unpinned ID to the allocator."""
        if page in self._readers:
            raise RuntimeError("Cannot evict a page with live readers")
        self._idle.pop(page, None)
        key = self._keys.pop(page, None)
        if key is not None:
            entry = self._index[key]
            del entry.pages[page]
            if not entry.pages:
                del self._index[key]
        self._return_page(page)

    def _trim(self, keep):
        while len(self._idle) > keep:
            self._forget(next(iter(self._idle)))
            self._evictions += 1

    def clear_namespace(self, namespace):
        """Discard idle pages after the scheduler cancels this namespace."""
        for page in tuple(self._idle):
            if self._keys[page][0] == namespace:
                self._forget(page)

    def _unpin(self, page, *, discard=False):
        count = self._readers[page]
        if count > 1:
            self._readers[page] -= 1
            return
        del self._readers[page]
        key = self._keys.get(page)
        # Keep at most one unowned copy of a terminal fragment. Any
        # remaining live copy can supply its immutable prompt portion.
        if discard or key is None or len(self._index[key].pages) > 1 or not self._max_idle:
            self._forget(page)
        else:
            self._idle[page] = None

    def reconcile(self, active, *, discard=False):
        """Release provisional pages on rollback, or cache retired prompts in LRU order."""
        keep = {slot.lease for slot in active}
        for lease in tuple(self._leases):
            if lease not in keep:
                del self._readonly[lease]
                del self._pinned[lease]
                # Retain the usable head of a prompt when the idle budget is small.
                for page in reversed(self._leases.pop(lease)):
                    self._unpin(page, discard=discard)
        self._trim(self._max_idle)

    def _table(self, slots):
        pages, immutable = [], []
        for slot in slots:
            if slot.lease not in self._leases or slot.length >= slot.capacity:
                raise ValueError("Stale or exhausted KV lease")
            pages.append(self._leases[slot.lease][:slot.length // self.page_size + 1])
            immutable.append(self._readonly[slot.lease])
        return PagedStep(self._storage, self.page_size, [s.length for s in slots], pages,
                         backend=self.backend, readonly_pages=immutable)

    def _match(self, layout):
        """Find the last usable native boundary and the exact next-token result."""
        stop = cursor = 0
        for key, boundary in zip(layout.keys, layout.stops, strict=True):
            entry = self._index.get(key)
            if entry is None:
                break
            if 0 < boundary < layout.length and entry.cursor is not None:
                stop, cursor = boundary, entry.cursor
        else:
            if entry.prediction is not None:
                return layout.length, entry.cursor, entry.prediction
        return stop, cursor, None

    def _restore(self, layout, length, cursor):
        """Materialize only the legal prefix needed by a native suffix prefill.

        This variant is never used by an exact cache hit or a decode step.
        The dense model continues to own image insertion and rotary indices.
        """
        device = self._storage.device
        count = (length + self.page_size - 1) // self.page_size
        ids = [next(iter(self._index[key].pages)) for key in layout.keys[:count]]
        offsets = torch.tensor(ids, device=device, dtype=torch.long)[:, None] * self.page_size
        columns = (offsets + torch.arange(self.page_size, device=device)).flatten()[:length]
        slab = self._storage.index_select(1, columns).transpose(1, 2).unsqueeze(1)
        kv = DecoderCache(self._owner, length, 1, _layer_views(slab))
        self._restored += length
        return MultimodalCache(kv, torch.ones(1, length, dtype=torch.bool, device=device),
                               torch.tensor([cursor], dtype=torch.long, device=device))

    def _forward(self, model, prompt, layout, stop, cursor):
        inputs = collate_prompts(model.config, (prompt,), device=self._storage.device)
        if stop:
            rows, _ = model.plan_prefix(inputs, self.page_size)
            row, = rows
            matched = next(i + 1 for i, b in enumerate(row.blocks) if b.stop == stop)
            previous = self._restore(layout, stop, cursor)
            result = model.prefill_suffix(row.suffix(matched), previous)
            self._partial += 1
        else:
            if model.config.model_type == "llama4":
                result = model.forward_features(**inputs, use_cache=True)
            else:
                result = model.prefill_suffix(inputs, None)
            self._cold += 1
        cache = result.past_key_values
        if cache.length != layout.length:
            raise ValueError("Native prefill returned a truncated or padded prompt")
        planes = self._validate(cache, layout.length)
        positions = result.position_ids
        if positions.ndim == 3:
            positions = positions[0]
        # At a complete media boundary all text axes agree. At the last
        # token use the model's authoritative next coordinate, also for
        # image-only prompts with non-diagonal final rotary coordinates.
        ends = [n for n in layout.stops if stop < n < layout.length]
        cursors = {}
        if ends:
            values = (positions[0, [n - stop - 1 for n in ends]] + 1).tolist()
            cursors.update(zip(ends, values, strict=True))
        cursors[layout.length] = int(cache.next_position[0])
        logits = model.lm_head(result.last_hidden_state[:, -1])
        return planes, cursors, logits

    @torch.inference_mode()
    def _pin(self, layout, capacity, planes, cursors, prediction):
        size = self.page_size
        count = self.columns(capacity) // size
        assigned = [None] * count
        source = None
        held = []
        # Pin every needed source before evicting any LRU page. An idle
        # terminal fragment can transfer ownership without a device copy.
        for index, key in enumerate(layout.keys):
            entry = self._index.get(key)
            if entry is None:
                continue
            page = next(iter(entry.pages))
            if index == layout.full and page in self._readers:
                source = page
                continue
            self._idle.pop(page, None)
            self._readers[page] = self._readers.get(page, 0) + 1
            assigned[index] = page
            held.append(page)

        allocated = ()
        lease = object()
        try:
            needed = count - len(held)
            if len(self._readers) + needed > self.num_pages:
                raise BufferError("Shared page admission exceeds physical capacity")
            self._trim(self.num_pages - len(self._readers) - needed)
            allocated = self._allocate_pages(needed)
            new = iter(allocated)
            missing = []
            for index in range(count):
                if assigned[index] is None:
                    assigned[index] = next(new)
                    if index < len(layout.keys):
                        missing.append(index)
            # On an exact hit all complete pages are already pinned.
            # Only a concurrently owned fragment needs a separate writer.
            if source is not None:
                n = layout.length % size
                start = assigned[layout.full] * size
                column = source * size
                self._storage[:, start:start + n].copy_(self._storage[:, column:column + n])
                self._copied += n
                missing.pop()
            if missing:
                if planes is None:
                    raise RuntimeError("A full page vanished during an exact hit")
                self._copy_prompt(planes, assigned, layout.length, missing)
                self._copied += sum(min(size, layout.length - i * size) for i in missing)

            cursor = torch.tensor([cursors[layout.length]], device=self._storage.device, dtype=torch.long)
            slot = PagedSlot(lease, layout.length, capacity, count * self.page_bytes, cursor)
            for page in allocated:
                self._readers[page] = 1
            for index, key in enumerate(layout.keys):
                page = assigned[index]
                entry = self._index.get(key)
                if entry is None:
                    entry = _Entry({}, cursors.get(layout.stops[index]))
                    self._index[key] = entry
                entry.pages[page] = None
                self._keys[page] = key
            self._index[layout.keys[-1]].prediction = prediction
            self._leases[lease] = tuple(assigned)
            self._readonly[lease] = layout.full
            self._pinned[lease] = layout
            return slot
        except BaseException:
            self._pinned.pop(lease, None)
            self._leases.pop(lease, None)
            self._readonly.pop(lease, None)
            for page in allocated:
                self._readers.pop(page, None)
                self._forget(page)
            for page in held:
                self._unpin(page)
            self._trim(self._max_idle)
            raise

    def issue(self, model, prompt, layout, capacity, greedy):
        """Prepare one request. The scheduler publishes the group atomically."""
        stop, cursor, prediction = self._match(layout)
        if prediction is None:
            planes, cursors, logits = self._forward(model, prompt, layout, stop, cursor)
            prediction, = greedy(logits)
        else:
            self._hits += 1
            planes = None
            cursors = {layout.length: cursor}
        slot = self._pin(layout, capacity, planes, cursors, prediction)
        return slot, prediction, stop
