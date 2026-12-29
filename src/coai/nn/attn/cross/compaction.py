"""Repack the last visual route for text-only continuation.

Mllama extends generated text with the final cross-attention mask.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py
https://huggingface.co/docs/transformers/en/model_doc/mllama

This CoAI planner runs once at the prefill/decode boundary. It operates
on logical visibility and known physical addresses, never on similarities
between projected vectors. Two equal-looking keys are not interchangeable.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .indexed import TileIndex


@dataclass(frozen=True)
class DecodeTilePlan:
    """A common relocation map for all projected key and value layers.

    columns maps new logical columns to old ones, with -1 for padding.
    sources, when present, holds the old bank addresses in new bank order.
    Without an index, a relocated bank is broadcast over batch items.
    Private input rows keep private storage and have no sources table.
    """

    columns: Tensor
    sources: Tensor | None
    index: TileIndex | None
    input_width: int
    input_tiles: int

    @property
    def broadcast(self) -> bool:
        return self.sources is not None and self.index is None

    @property
    def visible(self) -> Tensor:
        return self.columns >= 0

    def remap_slots(self, slots: Tensor) -> Tensor:
        """Keep the original physical image coordinates for diagnostics."""
        if (slots.shape != (self.columns.size(0), self.input_width)
                or slots.device != self.columns.device or slots.dtype != torch.long):
            raise ValueError("Expected the original logical slot IDs")
        selected = slots.gather(1, self.columns.clamp_min(0))
        return selected.masked_fill(self.columns < 0, -1)

    def gather(self, operand: Tensor, patches: int) -> Tensor:
        """Copy only live tile blocks, including for noncontiguous inputs.

        Private operands are gathered independently per row. Both shared
        layouts fetch each retained physical tile once. Never call
        contiguous() on the expanded input or on the original bank.
        """
        batch, width = self.columns.shape
        if (type(patches) is not int or patches < 1 or operand.ndim != 4
                or operand.size(2) != self.input_tiles * patches
                or operand.device != self.columns.device):
            raise ValueError("Invalid projected tile geometry or device")
        if self.sources is not None:
            if operand.size(0) != 1 and not (operand.size(0) == batch and operand.stride(0) == 0):
                raise ValueError("A shared layout needs a single physical KV row")
            bank = operand[:1].unflatten(2, (self.input_tiles, patches))
            kept = bank.index_select(2, self.sources).flatten(2, 3)
            return kept.expand(batch, -1, -1, -1) if self.broadcast else kept

        if operand.size(0) != batch:
            raise ValueError("Private KV must have one row per batch item")
        _, heads, _, dim = operand.shape
        tiles = operand.unflatten(2, (self.input_width, patches))
        ids = self.columns.clamp_min(0)[:, None, :, None, None]
        result = tiles.gather(2, ids.expand(batch, heads, width, patches, dim))
        result.masked_fill_((self.columns < 0)[:, None, :, None, None], 0)
        return result.flatten(2, 3)


def _align_shared(rows, width):
    """Find one broadcast order without moving any row's visible keys.

    A widest row fixes all columns of a broadcast solution. A duplicate in
    that row would replicate an indexed bank tile, so keep indirection in
    that case. Every other row must be a subsequence of this order. Holes
    in the first or middle columns are allowed and remain invisible.
    """
    order = [address for _, address in max(rows, key=len)]
    positions = {address: i for i, address in enumerate(order)}
    if len(positions) != width:
        return None
    columns = []
    for row in rows:
        aligned = [-1] * width
        previous = -1
        for column, address in row:
            target = positions.get(address, -1)
            if target <= previous:
                return None
            aligned[target] = column
            previous = target
        columns.append(aligned)
    return columns, order


def plan_decode_tiles(
    route: Tensor, *, index: TileIndex | None = None, broadcast: bool = False,
) -> DecodeTilePlan | None:
    """Plan text continuation from an immutable last-valid-token route.

    Only the final valid text token matters. Computing a union over the
    entire prompt would keep stale image groups. Private and broadcast
    inputs need one width synchronization. An indexed layout transfers one
    small integer table to the host to identify surviving physical blocks
    and repeated logical uses. K/V tensors stay on device.

    Return None when the entire batch has no live tiles. Private and indexed
    layouts use the largest live count. A broadcast source keeps the union
    of live columns, avoiding per-layer gathers on disjoint routes. Neither
    logical width nor physical KV storage grows.
    """
    if route.ndim != 2 or route.dtype != torch.bool or not route.numel():
        raise ValueError("Expected nonempty boolean visibility [batch, tiles]")
    if type(broadcast) is not bool or (index is not None and broadcast):
        raise ValueError("Select either indexed or broadcast source storage")
    device = route.device
    _, original = route.shape
    ordinal = torch.arange(original, device=device)
    if broadcast:
        # Preserve zero batch stride. Packing disjoint rows into a narrower
        # index would save no physical KV and can allocate a private layer
        # on every token. Only remove columns unused by the entire batch.
        sources = route.any(0).nonzero().flatten()
        if not sources.numel():
            return None
        columns = torch.where(route.index_select(1, sources), sources, -1)
        return DecodeTilePlan(columns, sources, None, original, original)
    if index is None:
        width = int(route.sum(1).max().item())
        if not width:
            return None
        selected = torch.where(route, ordinal, original).sort(1).values[:, :width]
        columns = selected.masked_fill(selected == original, -1)
        return DecodeTilePlan(columns, None, None, original, original)

    if index.ids.shape != route.shape or index.ids.device != device:
        raise ValueError("Address table does not match the last route")
    ids = index.ids
    # Distinguish masked columns from a malformed route exposing padding.
    addresses = torch.where(route, ids, -2).tolist()
    rows = [[(j, addr) for j, addr in enumerate(row) if addr != -2] for row in addresses]
    if any(address < 0 for row in rows for _, address in row):
        raise ValueError("The last route exposes a missing physical tile")
    width = max(map(len, rows))
    if not width:
        return None
    physical = index.tiles
    aligned = _align_shared(rows, width)
    target = None
    if aligned is not None:
        columns, sources = aligned
    else:
        # Different orders and partial overlap require per-row addressing.
        # Preserve distinct logical occurrences while retaining each source
        # exactly once. Missing addresses cannot contribute to attention.
        placement = {}
        columns, compact = [], []
        for row in rows:
            padding = [-1] * (width - len(row))
            columns.append([column for column, _ in row] + padding)
            compact.append([placement.setdefault(addr, len(placement)) for _, addr in row] + padding)
        sources = list(placement)
        target = TileIndex(
            compact, tiles=len(sources), block_size=index.block_size,
            device=device,
        )

    return DecodeTilePlan(
        torch.tensor(columns, dtype=torch.long, device=device),
        torch.tensor(sources, dtype=torch.long, device=device), target, original, physical,
    )
