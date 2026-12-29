"""Indirect cross-attention over a compact bank of projected image tiles.

A storage address is independent of an image's position in a prompt. An
image may have many logical occurrences but only one physical projection.
The attention reduction still visits *every* visible occurrence.

References
----------
- Block tables in vLLM: https://docs.vllm.ai/en/stable/design/paged_attention/
- Online normalization: https://arxiv.org/abs/1805.02867
- Merging attention states: https://docs.flashinfer.ai/tutorials/recursive_attention.html

CoAI's implementation uses PyTorch indexing and an FP32 online reduction.
The image placement policy and occurrence-level mask are local to CoAI.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class IndexedTilePlan:
    """Host-side layout with separate physical, logical and image coordinates.

    sources contains (first occurrence, starting bank tile, tile count).
    addresses maps a compact row column to its bank tile. slots maps the
    same column to a position in the row's original rectangular image grid.
    Padding has -1 in both tables. The plan retains no image fingerprints.
    """

    tiles: int
    sources: tuple[tuple[int, int, int], ...]
    addresses: tuple[tuple[int, ...], ...]
    slots: tuple[tuple[int, ...], ...]


def plan_indexed_tiles(
    identities: Sequence[bytes], counts: Sequence[Sequence[int]], tile_limit: int,
) -> IndexedTilePlan:
    """Pack each distinct image once without widening a row's attention mask.

    The caller supplies collision-resistant content identities in row-major
    order, including geometry and dtype. Process only one trust domain per
    invocation. Repeated images within one row have distinct logical columns
    so that two markers can be enabled and disabled independently.
    """
    if type(tile_limit) is not int or tile_limit < 1:
        raise ValueError("Expected a positive tile limit")
    if not identities or sum(map(len, counts)) != len(identities):
        raise ValueError("Expected one identity per image and at least one image")
    if any(type(n) is not int or not 1 <= n <= tile_limit for row in counts for n in row):
        raise ValueError("Invalid active tile count")
    width = max(map(sum, counts))
    locations = {}
    sources, addresses, slots = [], [], []
    cursor = tiles = 0
    for row in counts:
        indices, physical = [], []
        for col, size in enumerate(row):
            identity = identities[cursor]
            if not isinstance(identity, bytes) or not identity:
                raise ValueError("Expected nonempty byte identities")
            if identity not in locations:
                locations[identity] = tiles, size
                sources.append((cursor, tiles, size))
                tiles += size
            start, original_size = locations[identity]
            if original_size != size:
                raise ValueError("A repeated image cannot change its tile geometry")
            indices.extend(range(start, start + size))
            physical.extend(range(col * tile_limit, col * tile_limit + size))
            cursor += 1
        pad = [-1] * (width - len(indices))
        addresses.append(tuple(indices + pad))
        slots.append(tuple(physical + pad))
    return IndexedTilePlan(tiles, tuple(sources), tuple(addresses), tuple(slots))


class TileIndex:
    """Validated tile addresses shared by all cross layers of one request.

    Validate on the host before copying a single small table to the device.
    Treat the issued table as read-only. No device-to-host checks are needed
    in the layer, query chunk or token loops.
    """

    def __init__(self, addresses, *, tiles: int, block_size: int, device):
        if type(tiles) is not int or tiles < 1 or type(block_size) is not int or block_size < 1:
            raise ValueError("Expected positive physical tile count and block size")
        if (not addresses or not addresses[0] or any(len(row) != len(addresses[0]) for row in addresses)
                or any(type(i) is not int or not -1 <= i < tiles for row in addresses for i in row)):
            raise ValueError("Expected rectangular host addresses in [-1, tiles)")
        self.ids = torch.tensor(addresses, dtype=torch.long, device=device)
        self.tiles = tiles
        self.block_size = block_size

    @property
    def nbytes(self) -> int:
        return self.ids.numel() * self.ids.element_size()

    def check(self, operand: Tensor, patches: int) -> None:
        """Verify a [1, kv_heads, physical_tiles * patches, head_dim] bank."""
        if (type(patches) is not int or patches <= 0 or operand.ndim != 4 or operand.size(0) != 1
                or operand.size(2) != self.tiles * patches or operand.device != self.ids.device):
            raise ValueError("Incompatible image bank geometry or device")

    def materialize(self, bank: Tensor, patches: int, rows: Tensor | None = None) -> Tensor:
        """Return a writable private batch for diagnostics or independent forks."""
        self.check(bank, patches)
        ids = self.ids if rows is None else self.ids.index_select(0, rows)
        gathered = _gather(bank, ids.clamp_min(0).reshape(-1), len(ids), patches)
        absent = (ids < 0).repeat_interleave(patches, dim=1)
        return gathered.masked_fill(absent[:, None, :, None], 0)


def _gather(bank: Tensor, flat_ids: Tensor, batch: int, patches: int) -> Tensor:
    """Fetch only this block. Keep each tile's full patch sequence contiguous."""
    tiles = bank[0].unflatten(1, (-1, patches))
    selected = tiles.index_select(1, flat_ids)
    return selected.unflatten(1, (batch, -1)).flatten(2, 3).transpose(0, 1)


def indexed_cross_attention(
    query: Tensor, key: Tensor, value: Tensor, index: TileIndex, route: Tensor, *, patches: int,
) -> Tensor:
    """Attend to an indexed visual bank with grouped queries and bounded reads.

    query is [batch, query_heads, queries, head_dim]. The K/V banks have one
    row, fewer or equal heads and a patch axis in physical tile order. route
    is a boolean [batch, queries or 1, logical_tiles] visibility tensor. A
    singleton query axis is useful when scoring several candidate answers.

    Fold query groups into the query length for each KV head. The largest
    score block has at most block_size * patches columns. For each row and
    query maintain a maximum, a sum of exponentials and a weighted value sum.
    An empty block contributes exactly zero, including before the first
    visible key. Completely masked queries return zeros with finite gradients.

    This operator implements deterministic attention without dropout. It is
    differentiable, though autograd may retain intermediates from all blocks.
    Model diagnostics requesting every weight use the materialized path.
    """
    index.check(key, patches)
    index.check(value, patches)
    if (query.ndim != 4 or not query.numel() or not key.numel() or value.shape != key.shape
            or not query.is_floating_point() or query.dtype != key.dtype or key.dtype != value.dtype
            or query.device != key.device or query.size(-1) != key.size(-1)
            or query.size(1) % key.size(1) or len(query) != len(index.ids)):
        raise ValueError("Invalid grouped query or image KV geometry, device or precision")
    batch, heads, length, dim = query.shape
    if (route.ndim != 3 or route.dtype != torch.bool or route.device != query.device
            or route.size(1) not in (1, length) or route.shape[::2] != index.ids.shape):
        raise ValueError("Expected boolean visibility over each logical tile")
    kv_heads = key.size(1)
    groups = heads // kv_heads
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    with torch.autocast(query.device.type, enabled=False):
        q = query.reshape(batch, kv_heads, groups * length, dim).to(dtype)
        peak = q.new_full((batch, kv_heads, groups * length, 1), -torch.inf)
        mass = torch.zeros_like(peak)
        total = torch.zeros_like(q)
        for start in range(0, index.ids.size(1), index.block_size):
            span = slice(start, start + index.block_size)
            ids = index.ids[:, span]
            flat = ids.clamp_min(0).reshape(-1)
            k = _gather(key, flat, batch, patches).to(dtype)
            # The matmul result is private scratch. Reuse it through masking,
            # rescaling and exp, leaving the final weights intact for backward.
            scores = torch.matmul(q, k.transpose(-1, -2))
            del k
            scores.mul_(dim ** -0.5)
            allowed = route[:, :, span] & (ids[:, None] >= 0)
            mask = allowed.repeat_interleave(patches, dim=-1)
            scores.unflatten(2, (groups, length)).masked_fill_(~mask[:, None, None], -torch.inf)
            # Keep -inf as the running maximum of an empty history. Using
            # zero permanently would underflow a later block of negative logits.
            next_peak = torch.maximum(peak, scores.detach().amax(-1, keepdim=True))
            shift = next_peak.masked_fill(next_peak == -torch.inf, 0)
            correction = (peak - shift).exp()
            weights = scores.sub_(shift).exp_()
            v = _gather(value, flat, batch, patches).to(dtype)
            total = total * correction + torch.matmul(weights, v)
            mass = mass * correction + weights.sum(-1, keepdim=True)
            peak = next_peak
            # Drop the Python references before allocating the next block.
            # Autograd keeps only the tensors needed by the recorded graph.
            del scores, weights, v, allowed, mask
        # Every nonempty row has a unit term from its maximum.
        return (total / mass.clamp_min(1)).reshape_as(query).to(query.dtype)
