"""Ragged text branches over immutable visual prompt snapshots.

Prefix decomposition follows Hydragen https://arxiv.org/abs/2402.05099
and KV ownership follows the distinction between matching a request prefix
and adding new state in SGLang https://arxiv.org/abs/2312.07104

A branch retains only its own valid key and value rows. Materializing one
branch produces an ordinary single-request decoder cache, so existing
sampling loops need no knowledge of shared attention or padding buckets.
"""

from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..nn.branch_pages import (
    BranchArena, BranchPagePlan, BranchPageStats, PageHistory, PageRow, validate_page_options,
)
from ..nn.page_metadata import PageTables, phase
from .multimodal import MultimodalCache
from .prefix.store import model_revision


@dataclass(frozen=True)
class BranchPrefill:
    """Dense model result before unpadding, ordered by owner then candidate.

    Only final-position logits are needed to start independent generation.
    Each layer holds the newly projected private K/V, never the prompt.
    A finite limit counts keys retained for the *next* query. A local
    attention window of one therefore retains zero preceding keys.
    """

    logits: Tensor
    layers: tuple[dict[str, Tensor], ...]
    limits: tuple[int | None, ...]

    @classmethod
    def project(cls, hidden, valid, head, layers, limits=None):
        """Apply the vocabulary projection once per last valid hidden state."""
        batch, count, time = valid.shape
        lengths = valid.long().sum(-1)
        expected = torch.arange(time, device=valid.device) < lengths[..., None]
        if (lengths == 0).any() or not torch.equal(valid, expected):
            raise ValueError("Cacheable branches must be nonempty and right padded")
        rows = torch.arange(batch * count, device=valid.device)
        last = hidden[rows, lengths.flatten() - 1]
        logits = head(last).unflatten(0, (batch, count))
        return cls(logits, tuple(layers), (None,) * len(layers) if limits is None else tuple(limits))


@dataclass(frozen=True)
class BranchGroup:
    """One prompt owner and its original request indices, ordered by length."""

    owner: int
    indices: tuple[int, ...]
    width: int

    @property
    def padded_tokens(self):
        return len(self.indices) * self.width


def plan_branches(owners, lengths, *, chunk_size, max_tokens):
    """Group siblings greedily by descending length with stable ties.

    The first sibling fixes the padded width. Later siblings cannot increase
    it. A hard admission limit bounds the padded token count per decoder
    call, including its embedding and feed-forward work. Reject oversized
    requests before making any calls instead of silently exceeding a budget.
    """
    for limit in (chunk_size, max_tokens):
        if type(limit) is not int or limit < 1:
            raise ValueError("Branch budgets must be positive integers")
    buckets = {}
    for i, (owner, length) in enumerate(zip(owners, lengths, strict=True)):
        if type(owner) is not int or owner < 0:
            raise ValueError("Expected a nonnegative owner index")
        if type(length) is not int or not 1 <= length <= max_tokens:
            raise ValueError("Branch length must be positive and fit max_tokens")
        buckets.setdefault(owner, []).append(i)
    groups = []
    for owner, indices in buckets.items():
        indices.sort(key=lambda i: -lengths[i])
        start = 0
        while start < len(indices):
            width = lengths[indices[start]]
            stop = start + min(chunk_size, max_tokens // width)
            groups.append(BranchGroup(owner, tuple(indices[start:stop]), width))
            start = stop
    return tuple(groups)


@dataclass(frozen=True)
class _Delta:
    owner: int
    length: int
    layers: tuple[dict[str, Tensor] | PageRow, ...]
    limits: tuple[int | None, ...]
    tables: PageTables | None = None
    index: int = 0


@dataclass(frozen=True)
class BranchBatch:
    """A read-only prompt and independent causal deltas in caller order.

    The parent cache must outlive these branches without in-place changes.
    Materialized caches own their tensors and may be mutated independently.
    """

    logits: Tensor
    groups: tuple[BranchGroup, ...]
    parent: MultimodalCache
    _versions: tuple
    _deltas: tuple[_Delta, ...]
    _arena: BranchArena | None = None
    _copied: int = 0
    _written: int = 0

    @property
    def table_bytes(self) -> int:
        """Resident device metadata shared by this batch's logical layers."""
        tables = self._deltas[0].tables
        return tables.values.nbytes if tables is not None else 0

    @property
    def page_stats(self) -> BranchPageStats | None:
        """Report physical arena use separately from logical branch sizes."""
        if self._arena is None:
            return None
        return self._arena.stats(self._deltas, self._copied, self._written)

    @property
    def lengths(self):
        return tuple(d.length for d in self._deltas)

    @property
    def owners(self):
        return tuple(d.owner for d in self._deltas)

    @property
    def private_kv_bytes(self):
        """Count logical projections, including repeated rows on shared pages."""
        if self._arena is not None:
            return sum(row.nbytes for delta in self._deltas for row in delta.layers)
        return sum(t.numel() * t.element_size()
                   for delta in self._deltas for layer in delta.layers for t in layer.values())

    @property
    def retained_kv_bytes(self):
        """Include the entire prepared prompt batch exactly once."""
        return self.parent.kv.nbytes + self.private_kv_bytes

    def _parents(self, parents, count):
        indices = _indices(range(len(self._deltas)) if parents is None else parents, count)
        if min(indices) < 0 or max(indices) >= len(self._deltas):
            raise ValueError("Parent index out of range")
        return tuple(self._deltas[i] for i in indices)

    def plan_advance(self, lengths, *, parents=None) -> BranchPagePlan:
        """Check physical capacity before projecting fresh tokens.

        Supply one positive valid-token count per child. Parents use the
        same convention as advance_branches. The result concerns the KV
        pool only. It does not check model context or temporary memory.
        """
        if self._arena is None:
            raise ValueError("Capacity planning requires paged branches")
        if isinstance(lengths, Tensor) and lengths.ndim != 1:
            raise ValueError("Expected one length per child")
        if not isinstance(lengths, (Tensor, tuple, list, range)) or not len(lengths):
            raise ValueError("Expected a nonempty length sequence")
        sizes = _indices(lengths, len(lengths))
        if min(sizes) < 1:
            raise ValueError("Lengths must be positive")
        return self._arena.plan(self._parents(parents, len(sizes)), sizes)

    def materialize(self, model, index: int) -> MultimodalCache:
        """Issue one isolated snapshot for ordinary model.decode calls.

        A parent's rotary cursor can be much smaller than its physical
        width. Only newly visible text advances it. A local cache retains a
        suffix of the parent followed by a suffix of the private projections.
        Neither the parent nor siblings inherit this request's position.
        """
        if type(index) is not int or not 0 <= index < len(self._deltas):
            raise ValueError("Branch index out of range")
        if model_revision(model) != self._versions:
            raise ValueError("Stale branches or different model, device or precision")
        delta = self._deltas[index]
        row = slice(delta.owner, delta.owner + 1)
        cache = self.parent
        layers = []
        for prompt, private, limit in zip(cache.kv.layers, delta.layers, delta.limits, strict=True):
            current = {}
            if isinstance(private, PageRow):
                private = private.materialize()
            for name, suffix in private.items():
                previous = prompt[name][row]
                if limit is not None:
                    keep = max(0, limit - suffix.size(2))
                    previous = previous[:, :, max(0, previous.size(2) - keep):]
                current[name] = torch.cat((previous, suffix), dim=2)
            layers.append(current)
        kv = replace(cache.kv, batch_size=1, length=cache.length + delta.length, layers=tuple(layers))
        new_keys = cache.key_mask.new_ones((1, delta.length))
        mask = torch.cat((cache.key_mask[row], new_keys), dim=1)
        cursor = cache.next_position[row] + delta.length
        return _snapshot(cache, kv, mask, cursor, delta.owner)


def _snapshot(cache, kv, mask, cursor, owner):
    """Delegate model-specific row metadata such as PrefixLM boundaries."""
    build = getattr(cache, "branch_snapshot", None)
    if build is not None:
        return build(kv, mask, cursor, owner)
    return replace(cache, kv=kv, key_mask=mask, next_position=cursor)


def _view(cache, owner):
    """Slice one row without copying a large parent, even for packed KV."""
    span = slice(owner, owner + 1)
    layers = tuple({name: value[span] for name, value in layer.items()} for layer in cache.kv.layers)
    kv = replace(cache.kv, batch_size=1, layers=layers)
    return _snapshot(cache, kv, cache.key_mask[span], cache.next_position[span], owner)


def branch_context(cache, valid, past):
    """Attach read-only private histories to each logical invocation.

    The prompt cache itself never acquires mutable per-branch information.
    Full suffix lengths advance RoPE even when local KV rows have expired.
    In recurrent stacks, layer offsets count visits, including tied blocks.
    """
    start = cache.next_position[:, None, None]
    if past is None:
        return start, cache.kv.layers
    if valid.size(0) != 1 or valid.size(1) != len(past):
        raise ValueError("Group private continuations by their original owner")
    offsets = start.new_tensor([row.length for row in past])
    resident = past[0].tables
    selected = resident.select(past) if resident is not None else None
    history = []
    for i, layer in enumerate(cache.kv.layers):
        rows = tuple(row.layers[i] for row in past)
        private = PageHistory(rows, tables=selected, depth=i) if isinstance(rows[0], PageRow) else rows
        history.append(dict(layer, private=private))
    return start + offsets[None, :, None], tuple(history)


def _pack(group, lengths, result, past, update):
    """Combine only live private projections into compact, independent rows.

    One concatenation per layer and stream copies the new tokens alongside
    the surviving tail of each earlier branch. No stopped rows, padding,
    expired keys or earlier parent views remain in the new allocation.
    """
    sizes = tuple(lengths[i] for i in group.indices)
    previous = (0,) * len(sizes) if past is None else tuple(d.length for d in past)
    total = tuple(old + new for old, new in zip(previous, sizes, strict=True))
    packed = [[] for _ in sizes]
    for depth, (layer, limit) in enumerate(zip(result.layers, result.limits, strict=True)):
        if update is not None:
            with phase("append", layer["key"].device):
                rows = update.append(depth, layer, sizes, past, limit)
            for blocks, row in zip(packed, rows, strict=True):
                blocks.append(row)
            continue
        keep = total if limit is None else tuple(min(size, limit) for size in total)
        parts = {}
        for name, tensor in layer.items():
            cuts = []
            for j, size in enumerate(sizes):
                earlier = keep[j] - size
                if earlier > 0:
                    old = past[j].layers[depth][name]
                    cuts.append(old[:, :, -earlier:])
                cuts.append(tensor[j:j + 1, :, max(0, -earlier):size])
            parts[name] = torch.cat(cuts, dim=2).split(keep, dim=2)
        for j, blocks in enumerate(packed):
            blocks.append({name: values[j] for name, values in parts.items()})
    for index, length, layers in zip(group.indices, total, packed, strict=True):
        yield index, _Delta(group.owner, length, tuple(layers), result.limits)


def _indices(values, count):
    if isinstance(values, Tensor):
        if values.shape != (count,) or values.dtype not in (torch.long, torch.int32):
            raise ValueError("Use one integer index per request")
        values = values.tolist()
    if (not isinstance(values, (tuple, list, range)) or len(values) != count
            or any(type(x) is not int for x in values)):
        raise ValueError("Use one integer index per request")
    return tuple(values)


def _extend(model, cache, versions, tokens, lengths, owners, previous, chunk_size, max_tokens,
            tile_size, update):
    if model_revision(model) != versions:
        raise ValueError("Prefix is stale or belongs to a different model")
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError("Expected positive tile_size")
    device = cache.key_mask.device
    if (tokens.ndim != 2 or not tokens.numel() or tokens.dtype not in (torch.long, torch.int32)
            or tokens.device != device):
        raise ValueError("Expected integer suffixes [requests, time] on the prompt device")
    count, width = tokens.shape
    if owners is None:
        if cache.kv.batch_size != 1:
            raise ValueError("Specify owners for multiple prepared prompts")
        owners = [0] * count
    owners = _indices(owners, count)
    lengths = _indices(lengths, count) if lengths is not None else (width,) * count
    if max(owners) >= cache.kv.batch_size or max(lengths) > width:
        raise ValueError("Owner or length exceeds the input shape")
    groups = plan_branches(owners, lengths, chunk_size=chunk_size, max_tokens=max_tokens)
    config = model.config
    fill = next(i for i in range(config.vocab_size) if i not in config.media_ids)
    deltas = [None] * count
    logits = None
    owner, view = None, None
    for group in groups:
        if owner != group.owner:
            owner = group.owner
            view = _view(cache, owner)
        rows = torch.tensor(group.indices, device=device)
        ids = tokens[:, :group.width].index_select(0, rows)
        sizes = torch.tensor([lengths[i] for i in group.indices], device=device)
        valid = torch.arange(group.width, device=device) < sizes[:, None]
        ids = ids.masked_fill(~valid, fill)[None]
        past = None if previous is None else tuple(previous[i] for i in group.indices)
        if past is None:
            result = model.branch_prefill(ids, view, attention_mask=valid[None], tile_size=tile_size)
        else:
            result = model._branches(ids, view, valid[None], tile_size, retain=True, past=past)
        if logits is None:
            logits = result.logits.new_empty((count, result.logits.size(-1)))
        logits.index_copy_(0, rows, result.logits[0])
        for index, delta in _pack(group, lengths, result, past, update):
            deltas[index] = delta
        del result
    if update is not None:
        if update.arena.table_mode == "incremental":
            # Publish only after all scheduled groups have acquired their
            # leases. A failure here still triggers the arena's rollback.
            tables = PageTables.publish(deltas, previous)
            deltas = [replace(d, tables=tables, index=i) for i, d in enumerate(deltas)]
        return BranchBatch(logits, groups, cache, versions, tuple(deltas),
                           update.arena, update.copied, update.written)
    return BranchBatch(logits, groups, cache, versions, tuple(deltas))


@torch.no_grad()
def fork_branches(model, prefix, tokens, lengths, owners, *, chunk_size, max_tokens, tile_size,
                  page_size=None, max_pages=None, table_mode="rebuild"):
    """Evaluate suffixes with compact storage or a bounded per-layer arena.

    Set both page_size (tokens) and max_pages (per logical layer) to
    retain immutable snapshots with copy-on-write tails. See the page
    sharing algorithm at https://arxiv.org/abs/2309.06180
    """
    if not callable(getattr(model, "branch_prefill", None)):
        raise ValueError("This family does not implement cacheable text branches")
    validate_page_options(page_size, max_pages, table_mode)
    arena = BranchArena(page_size, max_pages, table_mode) if page_size is not None else None
    with arena.update() if arena is not None else nullcontext() as update:
        return _extend(model, prefix.cache, prefix.versions, tokens, lengths, owners, None,
                       chunk_size, max_tokens, tile_size, update)


@torch.no_grad()
def advance_branches(model, batch, tokens, lengths=None, *, parents=None, chunk_size=4,
                     max_tokens=4096, tile_size=128):
    """Append fresh text to selected branches without copying prompt KV.

    Each row gives the new tokens for one child. The corresponding parent
    indexes the current batch, not the initial prompt. Omitting parents
    continues every row once. Reorder, repeat or drop indices to implement
    beam expansion, pruning or compaction. Inputs are never modified.
    """
    if not isinstance(batch, BranchBatch) or tokens.ndim != 2 or not tokens.numel():
        raise ValueError("Expected a branch batch and nonempty [children, time] token IDs")
    previous = batch._parents(parents, len(tokens))
    with batch._arena.update() if batch._arena is not None else nullcontext() as update:
        return _extend(model, batch.parent, batch._versions, tokens, lengths,
                       tuple(row.owner for row in previous), previous, chunk_size, max_tokens,
                       tile_size, update)
