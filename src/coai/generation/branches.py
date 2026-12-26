"""Ragged text branches over immutable visual prompt snapshots.

Prefix decomposition follows Hydragen https://arxiv.org/abs/2402.05099
and KV ownership follows the distinction between matching a request prefix
and adding new state in SGLang https://arxiv.org/abs/2312.07104

A branch retains only its own valid key and value rows. Materializing one
branch produces an ordinary single-request decoder cache, so existing
sampling loops need no knowledge of shared attention or padding buckets.
"""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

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
    layers: tuple[dict[str, Tensor], ...]
    limits: tuple[int | None, ...]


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

    @property
    def lengths(self):
        return tuple(d.length for d in self._deltas)

    @property
    def owners(self):
        return tuple(d.owner for d in self._deltas)

    @property
    def private_kv_bytes(self):
        """Count compact private projections, excluding logits and metadata."""
        return sum(t.numel() * t.element_size()
                   for delta in self._deltas for layer in delta.layers for t in layer.values())

    @property
    def retained_kv_bytes(self):
        """Include the entire prepared prompt batch exactly once."""
        return self.parent.kv.nbytes + self.private_kv_bytes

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
            for name, suffix in private.items():
                previous = prompt[name][row]
                if limit is not None:
                    keep = max(0, limit - suffix.size(2))
                    previous = previous[:, :, max(0, previous.size(2) - keep):]
                current[name] = torch.cat((previous, suffix), dim=2)
            layers.append(current)
        kv = replace(cache.kv, batch_size=1, length=cache.length + delta.length, layers=tuple(layers))
        new_keys = cache.key_mask.new_ones((1, delta.length))
        return replace(cache, kv=kv, key_mask=torch.cat((cache.key_mask[row], new_keys), dim=1),
                       next_position=cache.next_position[row] + delta.length)


def _view(cache, owner):
    """Slice one row without copying a large parent, even for packed KV."""
    span = slice(owner, owner + 1)
    layers = tuple({name: value[span] for name, value in layer.items()} for layer in cache.kv.layers)
    return replace(cache, kv=replace(cache.kv, batch_size=1, layers=layers),
                   key_mask=cache.key_mask[span], next_position=cache.next_position[span])


def _pack(group, lengths, result):
    """Drop padding and expired local tokens without pinning their storage.

    One concatenation per layer and projection amortizes allocation across
    siblings. Splitting the compact tensor into views preserves exact lengths.
    """
    sizes = tuple(lengths[i] for i in group.indices)
    packed = [[] for _ in sizes]
    for layer, limit in zip(result.layers, result.limits, strict=True):
        keep = sizes if limit is None else tuple(min(size, limit) for size in sizes)
        parts = {}
        for name, tensor in layer.items():
            cuts = [tensor[j:j + 1, :, size - keep[j]:size] for j, size in enumerate(sizes)]
            parts[name] = torch.cat(cuts, dim=2).split(keep, dim=2)
        for j, blocks in enumerate(packed):
            blocks.append({name: values[j] for name, values in parts.items()})
    for index, layers in zip(group.indices, packed, strict=True):
        yield index, _Delta(group.owner, lengths[index], tuple(layers), result.limits)


@torch.no_grad()
def fork_branches(model, prefix, tokens, lengths, owners, *, chunk_size, max_tokens, tile_size):
    """Evaluate text suffixes against prepared prompts, once per schedule group."""
    if not callable(getattr(model, "branch_prefill", None)):
        raise ValueError("This family does not implement cacheable text branches")
    if model_revision(model) != prefix.versions:
        raise ValueError("Prefix is stale or belongs to a different model")
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError("Expected positive tile_size")
    cache = prefix.cache
    device = cache.key_mask.device
    if (tokens.ndim != 2 or not tokens.numel() or tokens.dtype not in (torch.long, torch.int32)
            or tokens.device != device):
        raise ValueError("Expected integer suffixes [requests, time] on the prompt device")
    count, width = tokens.shape
    if owners is None:
        if cache.kv.batch_size != 1:
            raise ValueError("Specify owners for multiple prepared prompts")
        owners = [0] * count
    if lengths is None:
        lengths = [width] * count

    def indices(values):
        if isinstance(values, Tensor):
            if values.shape != (count,) or values.dtype not in (torch.long, torch.int32):
                raise ValueError("Use one integer index per request")
            values = values.tolist()
        if len(values) != count or any(type(x) is not int for x in values):
            raise ValueError("Use one integer index per request")
        return values

    lengths, owners = indices(lengths), indices(owners)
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
        result = model.branch_prefill(ids.masked_fill(~valid, fill)[None], view,
                                      attention_mask=valid[None], tile_size=tile_size)
        if logits is None:
            logits = result.logits.new_empty((count, result.logits.size(-1)))
        logits.index_copy_(0, rows, result.logits[0])
        for index, delta in _pack(group, lengths, result):
            deltas[index] = delta
        del result
    return BranchBatch(logits, groups, cache, prefix.versions, tuple(deltas))
