"""Persistent page tables for the *private* part of shared-prefix attention.

PagedAttention (Kwon et al.) https://arxiv.org/abs/2309.06180
Shared-prefix decomposition (Hydragen) https://arxiv.org/abs/2402.05099

The prompt remains in its model-native layout. Each logical decoder visit
has a separate pair of token-major arenas because sliding windows can expire
at different rates and rotary keys can have a higher precision than values.
An earlier branch is a rollback point for as long as its owner keeps it.

Arena operations are serialized on one thread and one CUDA stream. A page
number is only recycled when no live table can address its contents. This
also orders the next write after all outstanding reads on that stream.
"""

from dataclasses import dataclass
from threading import get_ident

import torch

from .page_metadata import rebuild


@dataclass(frozen=True)
class BranchPageStats:
    """Storage accounting in bytes, excluding prompts, logits and metadata.

    max_pages is a per-layer budget. Page counts and bytes sum over all
    logical layers, including repeated applications of a tied block.
    live_pages includes other reachable snapshots in the same arena.
    copied_bytes and written_bytes cover just the step creating this batch.
    """

    page_size: int
    max_pages: int
    live_pages: int
    batch_pages: int
    reserved_bytes: int
    batch_bytes: int
    copied_bytes: int
    written_bytes: int


@dataclass(frozen=True)
class BranchPagePlan:
    """Capacity at the peak of one append, with parent snapshots still live.

    Tuple entries follow logical decoder order, including recurrent visits.
    Planning reserves nothing. Recompute after another update or a change
    to the set of reachable snapshots.
    """

    max_pages: int
    live: tuple[int, ...]
    additional: tuple[int, ...]

    @property
    def required(self):
        """Minimum capacity per layer during the append, before pruning."""
        return tuple(a + b for a, b in zip(self.live, self.additional, strict=True))

    @property
    def fits(self):
        """Whether every layer has enough slots for the proposed children."""
        return max(self.required, default=0) <= self.max_pages


def _retention(available, length, limit):
    """Return old and fresh token counts after local window eviction."""
    if limit is None:
        return available, length
    return min(available, max(0, limit - length)), min(length, limit)


def validate_page_options(page_size, max_pages, table_mode="rebuild"):
    """Check storage policy and arena size before projecting a single token."""
    if table_mode not in ("rebuild", "incremental"):
        raise ValueError("Use rebuild or incremental for table_mode")
    if table_mode == "incremental" and page_size is None:
        raise ValueError("Incremental tables require page_size and max_pages")
    # Bound the physical allocation independently of table encoding.
    if page_size is None and max_pages is None:
        return
    if any(type(n) is not int or n < 1 for n in (page_size, max_pages)):
        raise ValueError("Specify both page_size and max_pages as positive integers")
    if page_size * max_pages >= 2**31:
        raise ValueError("Branch page capacity must fit signed 32-bit token indices")


class _Pool:
    """Token-major physical storage and all visible endpoints of each page."""

    def __init__(self, arena, key, value, limit):
        self.page_size = arena.page_size
        # A one-token local window never retains an earlier key.
        self.max_pages = 0 if limit == 0 else arena.max_pages
        self.device = key.device
        self.owner = get_ident()
        self.stream = torch.cuda.current_stream(self.device) if key.is_cuda else None
        self.heads, self.width = key.size(1), key.size(3)
        shape = (self.max_pages * self.page_size, self.heads, self.width)
        # An application can switch between inference_mode and no_grad
        # across requests. Persistent buffers must allow both contexts.
        with torch.inference_mode(False):
            self.key = key.new_empty(shape)
            self.value = value.new_empty(shape)
        self.token_bytes = self.heads * self.width * (key.element_size() + value.element_size())
        self.ends = {}
        self.free = []
        self.next_slot = 0

    def check(self):
        if self.owner != get_ident() or (
            self.stream is not None and torch.cuda.current_stream(self.device) != self.stream
        ):
            raise RuntimeError("Use the branch arena on its original thread and CUDA stream")

    def validate(self, key, value):
        self.check()
        if (key.size(-1) != self.width or key.size(-3) != self.heads or key.shape != value.shape
                or key.device != self.device or value.device != self.device
                or key.dtype != self.key.dtype or value.dtype != self.value.dtype):
            raise ValueError("Private cache projections must match their layer")

    def allocate(self):
        if self.free:
            return self.free.pop()
        if self.next_slot == self.max_pages:
            raise MemoryError("Branch KV capacity exhausted. Drop unused snapshots or increase max_pages")
        slot = self.next_slot
        self.next_slot += 1
        return slot


class _Lease:
    """A shared reference to the half-open interval [0, end) of one slot.

    Extending a partial page creates a new lease, even if the slot does
    not change. Dropping a speculative child then restores the exact
    high-water mark needed by the surviving parent.
    """

    __slots__ = ("pool", "slot", "end")

    def __init__(self, pool, slot, end):
        self.pool = pool
        self.slot = slot
        self.end = end
        pool.ends.setdefault(slot, set()).add(end)

    def __reduce__(self):
        raise TypeError("Materialize a branch before copying or serializing a live page table")

    def release(self):
        pool = self.pool
        if pool is None:
            return
        self.pool = None
        visible = pool.ends[self.slot]
        visible.remove(self.end)
        if not visible:
            del pool.ends[self.slot]
            pool.free.append(self.slot)

    def __del__(self):
        self.release()


@dataclass(frozen=True)
class PageRow:
    """One retained suffix. The first page may start after an expired prefix."""

    pool: _Pool
    pages: tuple[_Lease, ...]
    start: int
    length: int
    # A contiguous interval of the immediate parent's immutable ID sequence.
    skipped: int = 0
    inherited: int = 0

    @property
    def nbytes(self):
        return self.length * self.pool.token_bytes

    def materialize(self):
        """Gather a single unpadded row in the model's [1, K, T, D] layout."""
        self.pool.check()
        ids = torch.tensor([p.slot for p in self.pages], dtype=torch.long, device=self.pool.device)
        columns = torch.arange(self.start, self.start + self.length, device=self.pool.device)
        size = self.pool.page_size
        indices = ids[columns // size] * size + columns % size
        return {
            name: storage.index_select(0, indices).transpose(0, 1).unsqueeze(0)
            for name, storage in (("key", self.pool.key), ("value", self.pool.value))
        }


class PageHistory:
    """A layer's ordered request rows, kept alive until attention finishes."""

    def __init__(self, rows, *, tables=None, depth=None):
        self._tables = tables
        self._depth = depth
        self.rows = tuple(rows)
        self.pool = self.rows[0].pool
        if any(row.pool is not self.pool for row in self.rows):
            raise ValueError("All private rows in a layer must share the same arena")

    def validate(self, key, value, count):
        """Validate geometry before building either Torch or CUDA indices."""
        self.pool.validate(key, value)
        if len(self.rows) != count:
            raise ValueError("Expected one private history per branch")
        return [row.length for row in self.rows]

    def table(self):
        """Get this layer's published view or rebuild from the live leases."""
        self.pool.check()
        if self._tables is not None:
            view = self._tables.layer(self._depth)
            # A strided layer can start inside a larger request row. Check
            # the geometry before exposing the bounding span to the driver.
            if (view.ndim != 2 or view.size(0) != len(self.rows) or view.size(1) < 2
                    or view.stride(1) != 1 or view.stride(0) < view.size(1)
                    or view.dtype != torch.int32 or view.device != self.pool.device):
                raise ValueError("Invalid resident page table shape, strides, dtype or device")
            return view
        return rebuild(self.rows, self.pool.device)

    def tile(self, table, columns, batch, branches):
        """Gather only visible negative columns, zeroing empty row padding.

        Zero masked values too. Unused cells in an arena are uninitialized
        and multiplying a masked zero weight by NaN can poison a reduction.
        """
        offset = table[:, 1:2] + columns
        valid = offset >= 0
        absolute = offset.clamp_min(0) + table[:, :1]
        size = self.pool.page_size
        blocks = table.gather(1, 2 + absolute // size)
        indices = (blocks.long() * size + absolute % size).flatten()

        def gather(storage):
            values = storage.index_select(0, indices).unflatten(0, valid.shape)
            values.masked_fill_(~valid[..., None, None], 0)
            return values.unflatten(0, (batch, branches)).permute(0, 3, 1, 2, 4)

        return gather(self.pool.key), gather(self.pool.value)


class BranchArena:
    """Allocate independent layer pools lazily with the projection's dtype."""

    def __init__(self, page_size, max_pages, table_mode="rebuild"):
        validate_page_options(page_size, max_pages, table_mode)
        self.table_mode = table_mode
        if page_size is None:
            raise ValueError("An arena needs a page_size and max_pages")
        self.page_size = page_size
        self.max_pages = max_pages
        self.pools = []

    def update(self):
        return _Update(self)

    def plan(self, selected, lengths):
        """Compute the peak for one append using host metadata alone.

        Every existing slot stays live until the operation completes.
        The first child at the highest visible endpoint can extend its
        page for free. Siblings sharing that endpoint need their own
        tail. The number of slots is independent of processing order.
        """
        live, additional = [], []
        for depth, pool in enumerate(self.pools):
            pool.check()
            live.append(len(pool.ends))
            claimed = set()
            needed = 0
            for delta, length in zip(selected, lengths, strict=True):
                row = delta.layers[depth]
                keep, fresh = _retention(row.length, length, delta.limits[depth])
                if keep and row.pages[-1].end < self.page_size:
                    tail = row.pages[-1]
                    if tail.slot in claimed or max(pool.ends[tail.slot]) > tail.end:
                        needed += 1
                    else:
                        claimed.add(tail.slot)
                    fresh = max(0, fresh - (self.page_size - tail.end))
                needed += (fresh + self.page_size - 1) // self.page_size
            additional.append(needed)
        return BranchPagePlan(self.max_pages, tuple(live), tuple(additional))

    def stats(self, deltas, copied, written):
        """Distinguish the current batch's footprint from the arena reservation."""
        active = {(row.pool, page.slot) for delta in deltas for row in delta.layers for page in row.pages}
        return BranchPageStats(
            self.page_size, self.max_pages, sum(len(p.ends) for p in self.pools), len(active),
            sum(p.token_bytes * p.max_pages for p in self.pools) * self.page_size,
            sum(pool.token_bytes for pool, _ in active) * self.page_size, copied, written,
        )


class _Update:
    """Journal newly issued leases across all owners, layers and groups.

    An exception may retain a traceback (and hence partially built rows).
    Explicit rollback must release reservations before returning control
    to a caller that might retry immediately with fewer branches.
    """

    def __init__(self, arena):
        self.arena = arena
        self.created = []
        self.copied = 0
        self.written = 0

    def __enter__(self):
        for pool in self.arena.pools:
            pool.check()
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            for lease in reversed(self.created):
                lease.release()
        self.created.clear()

    def _lease(self, pool, slot, end):
        page = _Lease(pool, slot, end)
        self.created.append(page)
        return page

    def _plan(self, pool, previous, keep, fresh):
        """Return one persistent row and the physical runs for new tokens."""
        size = pool.page_size
        start = first = 0
        pages = []
        if keep:
            if previous.pool is not pool or keep > previous.length:
                raise ValueError("Incompatible private history")
            expired = previous.start + previous.length - keep
            first, start = divmod(expired, size)
            pages.extend(previous.pages[first:])

        inherited = len(pages)
        writes = []
        if pages and pages[-1].end < size:
            tail = pages.pop()
            slot, end = tail.slot, tail.end
            # A sibling has already used the next position. Fork only the
            # surviving part of this page. Full earlier pages remain shared.
            length = min(fresh, size - end)
            if max(pool.ends[slot]) > end:
                slot = pool.allocate()
            pages.append(self._lease(pool, slot, end + length))
            if slot != tail.slot:
                inherited -= 1
                begin = 0 if len(pages) > 1 else start
                span = end - begin
                for storage in (pool.key, pool.value):
                    storage.narrow(0, slot * size + begin, span).copy_(
                        storage.narrow(0, tail.slot * size + begin, span)
                    )
                self.copied += span * pool.token_bytes
            writes.append((slot * size + end, length))
            fresh -= length
        while fresh:
            length = min(fresh, size)
            slot = pool.allocate()
            pages.append(self._lease(pool, slot, length))
            writes.append((slot * size, length))
            fresh -= length
        count = keep + sum(n for _, n in writes)
        return PageRow(pool, tuple(pages), start, count, first, inherited), writes

    def append(self, depth, layer, sizes, past, limit):
        """Store fresh projections only, after eviction and right unpadding."""
        key, value = layer["key"], layer["value"]
        if depth == len(self.arena.pools):
            self.arena.pools.append(_Pool(self.arena, key, value, limit))
        pool = self.arena.pools[depth]
        pool.validate(key, value)
        rows = []
        destinations = []
        sources = []
        for i, length in enumerate(sizes):
            previous = past[i].layers[depth] if past else None
            available = previous.length if previous else 0
            keep, fresh = _retention(available, length, limit)
            row, writes = self._plan(pool, previous, keep, fresh)
            rows.append(row)
            destinations.extend(writes)
            sources.append((length - fresh, length))
            self.written += fresh * pool.token_bytes

        if not destinations:
            return rows
        if key.size(2) == 1:
            # The common decode step scatters all fresh rows in two launches.
            # Source tensors can have non-contiguous head and channel strides.
            slots = torch.tensor([pos for pos, _ in destinations], device=key.device, dtype=torch.long)
            pool.key.index_copy_(0, slots, key[:, :, 0])
            pool.value.index_copy_(0, slots, value[:, :, 0])
        else:
            # A long prefill can cross many consecutive pages. Avoid an
            # O(tokens) host index list and skip all masked or expired K/V.
            runs = iter(destinations)
            for i, (start, stop) in enumerate(sources):
                while start < stop:
                    pos, length = next(runs)
                    for source, target in ((key, pool.key), (value, pool.value)):
                        target.narrow(0, pos, length).copy_(source[i, :, start:start + length].transpose(0, 1))
                    start += length
        return rows
