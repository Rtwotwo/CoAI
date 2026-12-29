"""Namespace-scoped immutable prompt pages for continuous multimodal decode.

https://arxiv.org/abs/2309.06180
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/block_pool.py

This engine is single-owner, greedy and stream-ordered. It indexes only
prompt KV. An exact hit borrows full pages and copies at most one partial
page into a private writer. A partial hit resumes at a complete native
block, either from a contiguous restore or directly from the page table.
"""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
from weakref import WeakValueDictionary

import torch

from ..cache_utils import DecoderCache
from ..ops.attn.paged_step import PagedStep
from .multimodal import MultimodalCache
from .page_arena import PageArena, PagedSlot
from .packed_suffix import evaluate_suffixes, select_suffix, suffix_inputs
from .paged_suffix import SuffixKV, extend_prompt
from .prefix.plan import block_identity
from .prefix.store import _layer_views
from .prefill_inputs import collate_prompts, validate_host_prompt
from .shared_prefill import cold_forward, evaluate_group, select_group
from .vision_suffix import ImageSpan, SharedImagePrompt, host_suffix, image_spans, registered_prefix


_Key = tuple[str, bytes]


@dataclass(frozen=True)
class PageLayout:
    """Content identities and safe model boundaries, with no device tensors."""

    keys: tuple[_Key, ...]
    stops: tuple[int, ...]
    length: int
    full: int
    media_end: int = 0
    images: tuple[ImageSpan, ...] = ()


def _layout(row, namespace, size, images=()):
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
    media_end = max((b.stop for b in row.blocks if b.kind != "text"), default=0)
    return PageLayout(tuple(keys), tuple(stops), n, n // size, media_end, images)


@dataclass(frozen=True)
class SharedPageInfo:
    """Instantaneous physical occupancy followed by cumulative work counters.

    borrowed_pages counts avoided copies across active leases, including
    multiple readers of the same page. Idle pages remain in the pool.
    copied_columns includes written prompt KV and partial-page copies.
    cold_forwards counts calls, including cold_batches multirow calls.
    batched_rows excludes exact aliases. padding_columns counts physical
    forward work discarded during page capture. direct_hits is a subset
    of partial_hits. direct_columns counts suffix tokens processed using
    paged prefix reads, including newly encoded visual positions.
    suffix_batches counts packed language forwards. suffix_rows excludes
    exact duplicates and rows processed through the singleton fallback.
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
    cold_batches: int = 0
    batched_rows: int = 0
    padding_columns: int = 0
    direct_hits: int = 0
    direct_columns: int = 0
    suffix_batches: int = 0
    suffix_rows: int = 0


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

    def __init__(self, model, budget, page_size, *, backend, resident_bytes, previous=None,
                 direct_suffix=False, batch_suffix=False, suffix_limit=None, vision=None, plan_on_cpu=False):
        super().__init__(model, budget, page_size, backend=backend, previous=previous)
        self._direct = direct_suffix
        self._plan_on_cpu = plan_on_cpu
        self.vision = vision
        self._batch_suffix = batch_suffix
        self._suffix_limit = suffix_limit
        self._suffix_batches = self._suffix_rows = 0
        self._direct_hits = self._direct_columns = 0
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
        self._batches = self._batched_rows = self._padding = 0

    def info(self):
        logical = sum(map(len, self._leases.values()))
        active = len(self._readers)
        return SharedPageInfo(
            self.page_size, self.num_pages, logical, active, logical - active, len(self._idle),
            self._hits, self._partial, self._cold, self._copied, self._restored, self._evictions,
            self._batches, self._batched_rows, self._padding,
            self._direct_hits, self._direct_columns, self._suffix_batches, self._suffix_rows,
        )

    def plan(self, model, prompt, namespace):
        """Skip device staging when an identical queued or active plan exists.

        The scheduler owns contiguous CPU copies by this point. Include all
        processor fields (including masks and geometry) in the fast lookup.
        A plan hit never grants a page lease. Check the live page table again
        at admission, since eviction or cancellation can happen in between.
        """
        return self._plan(model, prompt, namespace, {})

    def _plan(self, model, prompt, namespace, media_fingerprints, image_hints=None):
        """Only scheduler-owned inputs can carry validated media identities.

        The public plan entry point always hashes all fields. Interleaved
        text and its mask must be hashed for every request, even when the
        same handle is submitted twice. In the shared representation the
        media fields exist only as fingerprints. Include all of them even
        though the mapping itself contains just the two text tensors.
        """
        shared = isinstance(prompt, SharedImagePrompt)
        if shared and not (self._plan_on_cpu and image_hints and media_fingerprints):
            raise ValueError("Shared media requires registered host metadata")
        key = namespace, tuple(
            media_fingerprints[name] if name in media_fingerprints
            else block_identity([], kind=name, pixels=prompt[name])
            for name in sorted(prompt.keys() | media_fingerprints.keys())
        )
        layout = self._plans.get(key)
        if layout is not None:
            if shared and layout.images != tuple(image_hints.values()):
                raise ValueError("Registered media disagrees with the cached layout")
            return layout
        if shared:
            images = tuple(image_hints.values())
            row = registered_prefix(model.config, prompt, images, self.page_size)
            layout = _layout(row, namespace, self.page_size, images)
            self._plans[key] = layout
            return layout
        if self._plan_on_cpu:
            # The resulting row and all pixel views are transient. Publish
            # only immutable keys, native block boundaries and image spans.
            # Never move a live model or run its tower to validate a plan.
            validate_host_prompt(model.config, prompt)
            if image_hints:
                rows, _ = model._plan_cpu_prefix(prompt, self.page_size, image_hints=image_hints)
            else:
                rows, _ = model._plan_cpu_prefix(prompt, self.page_size)
        else:
            inputs = collate_prompts(model.config, (prompt,), device=self._storage.device)
            rows, _ = model.plan_prefix(inputs, self.page_size)
        row, = rows
        images = image_spans(model.config, row) if self._plan_on_cpu or self.vision is not None else ()
        if image_hints:
            # Detect layout drift before a page or a vision entry can be
            # borrowed. A raw image may legitimately appear between hints.
            parsed = {span.start: span for span in images}
            if any(parsed.get(start) != span for start, span in image_hints.items()):
                raise ValueError("Prepared image geometry disagrees with the native prefix plan")
        layout = _layout(row, namespace, self.page_size, images)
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
        if self.vision is not None:
            self.vision.clear(namespace)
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

    def _direct_forward(self, model, prompt, layout, stop, cursor):
        """Read from live or idle pages before any eviction or reservation.

        The scheduler owns this stream and holds its exclusive lock from
        lookup through capture. No page may be recycled between these two
        steps. A failed extension leaves the entire source read-only.
        """
        count = (stop + self.page_size - 1) // self.page_size
        pages = tuple(next(iter(self._index[key].pages)) for key in layout.keys[:count])
        if self.vision is not None and stop < layout.media_end:
            inputs, = self.vision.prepare(model, ((prompt, layout, stop),))
        else:
            inputs = suffix_inputs(model, prompt, layout, stop, self.page_size, self._storage.device)
        output = extend_prompt(
            model, self._decoder, inputs, self._storage, self.page_size, pages,
            stop, cursor, layout, self.backend,
        )
        self._partial += 1
        self._direct_hits += 1
        self._direct_columns += layout.length - stop
        return output

    def _forward(self, model, prompt, layout, stop, cursor):
        if stop and self._direct:
            return self._direct_forward(model, prompt, layout, stop, cursor)
        if stop:
            if self._plan_on_cpu:
                inputs = host_suffix(model.config, prompt, layout, stop, self._storage.device)
            else:
                inputs = collate_prompts(model.config, (prompt,), device=self._storage.device)
                rows, _ = model.plan_prefix(inputs, self.page_size)
                row, = rows
                matched = next(i + 1 for i, b in enumerate(row.blocks) if b.stop == stop)
                inputs = row.suffix(matched)
            previous = self._restore(layout, stop, cursor)
            result = model.prefill_suffix(inputs, previous)
            self._partial += 1
        else:
            if self.vision is not None and layout.images:
                inputs = self.vision.prepare(model, ((prompt, layout, 0),), cold=True)
            elif self._plan_on_cpu:
                inputs = {key: value.to(device=self._storage.device) for key, value in prompt.items()}
            else:
                inputs = collate_prompts(model.config, (prompt,), device=self._storage.device)
            result = cold_forward(model, inputs)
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
                if isinstance(planes, SuffixKV):
                    from ..ops.attn.paged_scatter import scatter_prompt_pages

                    tail, lengths, dest = planes.writable(assigned, missing, layout.length, size)
                    scatter_prompt_pages(self._storage, tail, size, lengths, dest, backend=self.backend)
                else:
                    self._copy_prompt(planes, assigned, layout.length, missing)
                self._copied += sum(min(size, layout.length - i * size) for i in missing)

            cursor = torch.tensor([cursors[layout.length]], device=self._storage.device, dtype=torch.long)
            slot = PagedSlot(lease, layout.length, capacity, count * self.page_bytes, cursor)
            for page in allocated:
                self._readers[page] = 1
            self._publish(slot, assigned, layout, cursors, prediction)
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

    def _publish(self, slot, pages, layout, cursors, prediction):
        """Index a fully captured row while the scheduler owns the arena."""
        for index, key in enumerate(layout.keys):
            page = pages[index]
            entry = self._index.get(key)
            if entry is None:
                entry = _Entry({}, cursors.get(layout.stops[index]))
                self._index[key] = entry
            entry.pages[page] = None
            self._keys[page] = key
        self._index[layout.keys[-1]].prediction = prediction
        self._leases[slot.lease] = tuple(pages)
        self._readonly[slot.lease] = layout.full
        self._pinned[slot.lease] = layout

    def _scatter(self, planes, lengths, destinations):
        """Transfer all visible columns. Future writer pages stay untouched."""
        if self.backend == "cuda":
            from ..ops.attn.paged_scatter import scatter_prompt_pages

            scatter_prompt_pages(self._storage, planes, self.page_size, lengths, destinations, backend="cuda")
            return
        # Consecutive physical pages usually dominate on a new CPU arena.
        # Retain the contiguous copy path for long runs and irregular strides.
        for index, (length, pages) in enumerate(zip(lengths, destinations, strict=True)):
            source = tuple(plane[index:index + 1] for plane in planes)
            self._copy_prompt(source, pages, length, range(len(pages)))

    @torch.inference_mode()
    def _capture_batch(self, rows, output):
        """Reserve and scatter independent rows before publishing any index.

        Only cold leaders are eligible. Their page keys cannot overlap with
        an active or idle lease. A failure at any point releases the entire
        allocation, including rows that have not entered the lease table.
        """
        counts = tuple(self.columns(row.capacity) // self.page_size for row in rows)
        lengths = tuple(row.layout.length for row in rows)
        needed = sum(counts)
        remaining = self.num_pages - len(self._readers) - needed
        if remaining < 0:
            raise BufferError("Cold prefill exceeds the shared page pool")
        self._trim(remaining)
        slots = []
        allocated = self._allocate_pages(needed)
        try:
            mappings, destinations = [], []
            offset = 0
            for i, (row, count) in enumerate(zip(rows, counts, strict=True)):
                pages = allocated[offset:offset + count]
                mappings.append(pages)
                destinations.append(pages[:len(row.layout.keys)])
                offset += count
                slots.append(PagedSlot(object(), lengths[i], row.capacity,
                                       count * self.page_bytes, output.next_position[i:i + 1]))
            self._scatter(output.planes, lengths, tuple(destinations))
            self._copied += sum(lengths)
            for page in allocated:
                self._readers[page] = 1
            for i, row in enumerate(rows):
                self._publish(slots[i], mappings[i], row.layout, output.cursors[i], output.predictions[i])
            return tuple(zip(slots, output.predictions, strict=True))
        except BaseException:
            for slot in slots:
                self._leases.pop(slot.lease, None)
                self._readonly.pop(slot.lease, None)
                self._pinned.pop(slot.lease, None)
            for page in allocated:
                self._readers.pop(page, None)
                self._forget(page)
            raise

    def _suffix_group(self, model, requests, start, budget):
        if not self._batch_suffix:
            return None
        if self._suffix_limit is not None:
            budget = min(budget, self._suffix_limit)
        return select_suffix(model, requests, start, self._index, self._match, self.page_size, budget)

    def admission_count(self, model, requests, conservative, max_columns):
        """Exceed the all-miss bound only for one completely planned group.

        No prior group may run between this lookup and the first forward.
        Recheck the same condition during issue so a stale plan can never
        authorize a larger amount of work.
        """
        group = self._suffix_group(model, requests, 0, max_columns)
        return max(conservative, group.end) if group is not None else conservative

    @torch.inference_mode()
    def _capture_suffixes(self, rows, group, output):
        """Hold every source first, scatter once, then publish all mappings.

        A source can have several readers in this group. Count each lease
        independently but charge its physical page only once. Recomputed
        positions in the last borrowed page are omitted by source_offsets.
        New pages, including per-reader growth capacity, have one owner.
        """
        from ..ops.attn.paged_scatter import scatter_prompt_pages

        size = self.page_size
        counts = tuple(self.columns(row.capacity) // size for row in rows)
        held, slots = [], []
        allocated = ()
        try:
            needed = sum(counts)
            for item in group.leaders:
                for page in item.borrowed:
                    self._idle.pop(page, None)
                    self._readers[page] = self._readers.get(page, 0) + 1
                    held.append(page)
                    needed -= 1
            remaining = self.num_pages - len(self._readers) - needed
            if remaining < 0:
                raise BufferError("Packed suffix reservations exceed the shared page pool")
            self._trim(remaining)
            allocated = self._allocate_pages(needed)
            lengths, offsets, targets, mappings = [], [], [], []
            physical = packed = 0
            for i, (row, item, count) in enumerate(zip(rows, group.leaders, counts, strict=True)):
                length = row.layout.length
                shared = len(item.borrowed)
                stop = physical + count - shared
                tail = allocated[physical:stop]
                physical = stop
                mappings.append(item.borrowed + tail)
                targets.append(tail[:len(row.layout.keys) - shared])
                offsets.append(packed + shared * size - item.start)
                lengths.append(length - shared * size)
                packed += length - item.start
                slots.append(PagedSlot(object(), length, row.capacity, count * self.page_bytes,
                                       output.next_position[i:i + 1]))
            if physical != needed or packed != group.columns:
                raise RuntimeError("Packed KV reservation disagrees with admission")
            scatter_prompt_pages(self._storage, output.planes, size, tuple(lengths), tuple(targets),
                                 source_offsets=tuple(offsets), backend=self.backend)
            for page in allocated:
                self._readers[page] = 1
            for i, row in enumerate(rows):
                self._publish(slots[i], mappings[i], row.layout, output.cursors[i], output.predictions[i])
            self._copied += sum(lengths)
            return tuple(zip(slots, output.predictions, strict=True))
        except BaseException:
            for slot in slots:
                self._leases.pop(slot.lease, None)
                self._readonly.pop(slot.lease, None)
                self._pinned.pop(slot.lease, None)
            for page in allocated:
                self._readers.pop(page, None)
                self._forget(page)
            for page in reversed(held):
                self._unpin(page)
            self._trim(self._max_idle)
            raise

    def _issue_suffixes(self, model, requests, group, greedy):
        """Release transient projections before materializing any duplicates."""
        rows = tuple(requests[item.index] for item in group.leaders)
        output = evaluate_suffixes(model, self._decoder, rows, group, self._storage,
                                   self.page_size, self.backend, greedy, vision=self.vision)
        captured = self._capture_suffixes(rows, group, output)
        self._partial += len(rows)
        self._direct_hits += len(rows)
        self._direct_columns += group.columns
        self._suffix_batches += 1
        self._suffix_rows += len(rows)
        return {item.index: (slot, prediction, item.start)
                for item, (slot, prediction) in zip(group.leaders, captured, strict=True)}

    def issue_group(self, model, requests, greedy, max_columns, *, batch_cold=True):
        """Return FIFO results and the actual forward cost including padding.

        Resolve hits just in time. Every preceding publication can turn a
        later prompt into a hit or evict a previously idle dependency.
        """
        start = work = 0
        remaining = sum(row.layout.length for row in requests)
        if remaining > max_columns and not self._batch_suffix:
            raise ValueError("Shared requests exceed the admitted prefill budget")
        results = []
        while start < len(requests):
            suffixes = self._suffix_group(model, requests, start, max_columns - work)
            if work + remaining > max_columns and (suffixes is None or suffixes.end != len(requests)):
                raise ValueError("Shared requests exceed the admitted prefill budget")

            if suffixes is not None:
                captured = self._issue_suffixes(model, requests, suffixes, greedy)
                end = suffixes.end
                work += suffixes.columns
            else:
                group = None
                if batch_cold:
                    group = select_group(
                        model, requests, start, self._index, extra_columns=max_columns - work - remaining,
                        max_columns=self.num_pages * self.page_size,
                    )
                if group is None:
                    row = requests[start]
                    result = self.issue(model, row.prompt, row.layout, row.capacity, greedy)
                    results.append(result)
                    work += row.layout.length - result[2]
                    remaining -= row.layout.length
                    start += 1
                    continue

                rows = tuple(requests[i] for i in group.indices)
                output = evaluate_group(model, rows, group.columns, self._storage, self._owner, greedy,
                                        vision=self.vision)
                self._cold += 1
                self._batches += 1
                self._batched_rows += len(rows)
                self._padding += group.columns - sum(r.layout.length for r in rows)
                batch = self._capture_batch(rows, output)
                del output
                captured = {i: (slot, prediction, 0)
                            for i, (slot, prediction) in zip(group.indices, batch, strict=True)}
                end = group.end
                work += group.columns

            for i in range(start, end):
                row = requests[i]
                remaining -= row.layout.length
                if i in captured:
                    results.append(captured[i])
                else:
                    # Every deferred duplicate borrows its still-live leader,
                    # even when that leader only requested a single token.
                    result = self.issue(model, row.prompt, row.layout, row.capacity, greedy)
                    if result[2] != row.layout.length:
                        raise RuntimeError("Lost a pinned duplicate during admission")
                    results.append(result)
            start = end
        if work > max_columns:
            raise RuntimeError("Batched prefill exceeded the physical token budget")
        return results, work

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
