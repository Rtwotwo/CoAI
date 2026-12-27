"""Immutable attention columns independent of hybrid recurrent snapshots.

Background on paged storage, prefix identity and hybrid attention
https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/stable/design/prefix_caching/
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/

A decoder can replay the same block from a different recurrent boundary.
Chunk shape, precision or the attention backend can change low bits.
Use the logical path only to find candidates. Reuse physical pages only
after checking every byte of every attention layer. The store owns the
lock and the two byte budgets. All mutations below run under that lock.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from .plan import PrefixBlock
from .streams import Publication


_Key = tuple[str, bytes]
_Columns = tuple[Tensor, ...]


@dataclass(eq=False, slots=True)
class AttentionPage:
    """Owned K,V pairs for a single block, without links to earlier pages."""

    key: _Key
    columns: _Columns
    size: int
    ready: Publication | None
    references: int = 0

    def acquire(self, readers) -> None:
        """Order each distinct writer once, including pages from an evicted edge."""
        if self.ready is None:
            return
        if self.ready not in readers:
            readers[self.ready] = self.ready.reader()
        stream = readers[self.ready]
        if stream is not None:
            for tensor in self.columns:
                tensor.record_stream(stream)


@dataclass(slots=True)
class _Slice:
    key: _Key
    start: int
    stop: int
    match: AttentionPage | None = None


class PageReservation:
    """Short-lived references while admitting one physical checkpoint edge.

    A matching page can lose its last current owner during eviction. The
    object stays alive in this reservation but must be charged again when
    it is reattached. No resident reference count changes until commit.
    """

    def __init__(self, pieces: list[_Slice]):
        self.pieces = pieces
        self.matches = {part.match for part in pieces if part.match is not None}
        self.credit = sum(page.size for page in self.matches)

    def dropped(self, page: AttentionPage) -> None:
        """Withdraw a discount when the corresponding resident charge disappears."""
        if page in self.matches:
            self.credit -= page.size


def _plane_views(kv) -> _Columns:
    """Keep only full-history attention, in deterministic layer and K,V order."""
    return tuple(
        layer[name] for layer in kv.layers if "memory" not in layer for name in ("key", "value")
    )


def _same_bits(left: Tensor, right: Tensor) -> Tensor:
    """Compare signed zero and NaN payloads exactly, also for half and BF16."""
    return (left.contiguous().view(torch.uint8) == right.contiguous().view(torch.uint8)).all()


def restore_page_layers(path) -> tuple[dict[str, Tensor], ...]:
    """Issue a private contiguous copy of the attention path and just its terminal recurrence."""
    pages = [page for node in path for page in node.pages]
    readers = {}
    for page in pages:
        page.acquire(readers)
    layers = []
    plane = 0
    for layer in path[-1].layers:
        if "memory" in layer:
            layers.append({key: value.clone() for key, value in layer.items()})
        else:
            # torch.cat also owns the destination for a one-page prefix.
            layers.append({
                "key": torch.cat([p.columns[plane] for p in pages], dim=2),
                "value": torch.cat([p.columns[plane + 1] for p in pages], dim=2),
            })
            plane += 2
    return tuple(layers)


class HybridPagePool:
    """Reference-counted pages scoped to a single model revision and namespace.

    The index may hold several numerical variants at the same logical
    position. A branch that reproduces the second variant can still share
    it. No input data or tensor views into a longer allocation are retained.
    """

    def __init__(self):
        self._variants: dict[_Key, list[AttentionPage]] = {}
        self.compared = 0
        self.mismatched = 0
        self.allocated_bytes = 0
        self.reused_bytes = 0

    def prepare(self, namespace: str, parent,
                blocks: tuple[PrefixBlock, ...], kv) -> PageReservation:
        """Resolve candidates with at most one device-to-host flag transfer per edge."""
        digest = parent.pages[-1].key[1] if parent is not None else b""
        start = parent.stop if parent is not None else 0
        planes = _plane_views(kv)
        if not planes or not blocks or blocks[-1].stop != kv.length or any(
            t.ndim != 4 or t.size(0) != 1 or t.size(2) != kv.length for t in planes
        ):
            raise ValueError("Expected a singleton full-history attention edge")
        pieces, checks, pairs = [], [], []
        readers = {}
        for block in blocks:
            if block.stop <= start:
                raise ValueError("Block endpoints must be strictly increasing")
            digest = sha256(digest + block.identity).digest()
            part = _Slice((namespace, digest), start, block.stop)
            pieces.append(part)
            for page in self._variants.get(part.key, ()):
                if len(planes) != len(page.columns) or any(
                    src.dtype != dst.dtype or src.device != dst.device
                    or src[:, :, start:block.stop].shape != dst.shape
                    for src, dst in zip(planes, page.columns)
                ):
                    continue
                page.acquire(readers)
                flags = [
                    _same_bits(current[:, :, start:block.stop], saved)
                    for current, saved in zip(planes, page.columns, strict=True)
                ]
                checks.append(torch.stack(flags).all())
                pairs.append((part, page))
            start = block.stop
        if checks:
            matches = torch.stack(checks).tolist()
            for (part, page), equal in zip(pairs, matches, strict=True):
                if equal:
                    part.match = page
            self.compared += len(matches)
            self.mismatched += matches.count(False)
        return PageReservation(pieces)

    def allocate(self, pending: PageReservation, kv, ready: Publication | None) -> tuple[AttentionPage, ...]:
        """Clone only unseen variants. Allocation failure leaves the index untouched."""
        planes = _plane_views(kv)
        pages = []
        for part in pending.pieces:
            if part.match is not None:
                pages.append(part.match)
            else:
                columns = tuple(
                    value[:, :, part.start:part.stop].clone(memory_format=torch.contiguous_format)
                    for value in planes
                )
                size = sum(x.numel() * x.element_size() for x in columns)
                pages.append(AttentionPage(part.key, columns, size, ready))
        return tuple(pages)

    def commit(self, pending: PageReservation, pages: tuple[AttentionPage, ...]) -> None:
        """Attach one reference per block after all private allocations succeeded."""
        for page in pages:
            if not page.references:
                self._variants.setdefault(page.key, []).append(page)
            page.references += 1
            if page in pending.matches:
                self.reused_bytes += page.size
            else:
                self.allocated_bytes += page.size

    def release(self, pages: tuple[AttentionPage, ...], pending: PageReservation | None = None) -> int:
        """Return the part of a departing edge that is still charged to other edges."""
        retained = 0
        for page in pages:
            if page.references < 1:
                raise RuntimeError("Attempted to release an unowned attention page")
            page.references -= 1
            if page.references:
                retained += page.size
                continue
            variants = self._variants[page.key]
            variants.remove(page)
            if not variants:
                del self._variants[page.key]
            if pending is not None:
                pending.dropped(page)
        return retained

    def audit(self, nodes) -> tuple[int, int, int, int]:
        """Check reachability, return physical bytes, savings, pages and references."""
        counts = Counter(page for node in nodes for page in node.pages)
        residents = {page for variants in self._variants.values() for page in variants}
        if residents != counts.keys() or any(p.references != n for p, n in counts.items()):
            raise RuntimeError("Attention page ownership diverged from resident checkpoints")
        physical = sum(p.size for p in residents)
        saved = sum(p.size * (n - 1) for p, n in counts.items())
        return physical, saved, len(residents), sum(counts.values())
