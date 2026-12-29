"""Static vision KV, per-request language KV and tile-to-key routing.

The separate clocks and gate behavior follow Meta's reference model
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py

A visual memory has a fixed set of keys per cross layer. Their addresses
are independent of language positions. An incremental append extends the
self-attention cache and retains the original vision memory by reference.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ....generation.multimodal import MultimodalCache
from ....nn.attn.cross import TileIndex, plan_decode_tiles


def _bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _indices(rows: Tensor, device, size):
    if (rows.ndim != 1 or not rows.numel() or rows.dtype != torch.long
            or (rows < 0).any() or (rows >= size).any()):
        raise ValueError("Expected a nonempty list of valid row indices")
    return rows.to(device)


def pack_tiles(features: Tensor, valid: Tensor, compact: bool):
    """Gather whole valid tiles before projection, preserving their original slots.

    Rows are padded to the largest active tile count in this batch. Unused
    entries receive an index of -1. The full-grid option preserves upstream
    column order and is useful when comparing every projected tensor.
    """
    b, images, tiles, patches, channels = features.shape
    flat = features.flatten(1, 2)
    ordinal = torch.arange(images * tiles, device=features.device)[None].expand(b, -1)
    if not compact:
        return flat.flatten(1, 2), ordinal
    active = valid.flatten(1)
    width = max(1, int(active.sum(1).max().item()))
    ranks = ordinal.masked_fill(~active, images * tiles).sort(1).values[:, :width]
    source = ranks.masked_fill(ranks == images * tiles, -1)
    columns = source.clamp_min(0)[:, :, None, None].expand(-1, -1, patches, channels)
    data = flat.gather(1, columns).masked_fill((source < 0)[:, :, None, None], 0.)
    return data.flatten(1, 2), source.contiguous()


@dataclass(frozen=True)
class MllamaVisionMemory:
    """Projected vision keys and values, reusable across different questions.

    layers follows the full decoder depth. Empty entries correspond to
    self-attention. slot_ids maps a stored tile to its original physical
    image and tile slot. No input pixel buffers are retained.
    """

    owner: object
    layers: tuple[dict[str, Tensor], ...]
    tile_mask: Tensor
    slot_ids: Tensor
    patches_per_tile: int
    revision: tuple | None
    tile_index: TileIndex | None = None
    decode_only: bool = False

    def projected(self, layer: int):
        """Pass bank metadata only to indexed cross-attention layers."""
        tensors = self.layers[layer]
        if self.tile_index is None:
            return tensors
        return dict(tensors, tile_index=self.tile_index)

    @property
    def visual_tokens(self):
        return self.tile_mask.sum((1, 2)) * self.patches_per_tile

    @property
    def layer_kv_bytes(self):
        # Batching budgets always describe logical prompt lengths, including
        # all duplicates and padding. Storage accounting is separate.
        if self.tile_index is not None:
            physical = self.tile_index.tiles
            logical = self.slot_ids.numel()
            return tuple(sum(_bytes(x) // physical * logical for x in layer.values()) for layer in self.layers)
        return tuple(sum(_bytes(x) for x in layer.values()) for layer in self.layers)

    @property
    def kv_bytes(self):
        return sum(self.layer_kv_bytes)

    @property
    def shared_rows(self) -> bool:
        """Whether the batch aliases one read-only image KV row."""
        return any(value.size(0) > 1 and value.stride(0) == 0
                   for layer in self.layers for value in layer.values())

    @property
    def storage_bytes(self) -> int:
        """Count each backing KV allocation once, excluding routing metadata.

        kv_bytes continues to report logical tensor sizes for existing
        bucket budgets. Issued memories never reference the LRU allocation.
        """
        buffers = {}
        for layer in self.layers:
            for value in layer.values():
                storage = value.untyped_storage()
                buffers[(value.device, storage.data_ptr())] = storage.nbytes()
        return sum(buffers.values())

    @property
    def nbytes(self):
        metadata = self.tile_index.nbytes if self.tile_index is not None else 0
        return self.kv_bytes + _bytes(self.tile_mask) + _bytes(self.slot_ids) + metadata

    def select(self, rows: Tensor):
        """Materialize a reordered batch, including duplicate image owners."""
        rows = _indices(rows, self.tile_mask.device, len(self.tile_mask))

        def gather(value):
            if self.tile_index is not None:
                return self.tile_index.materialize(value, self.patches_per_tile, rows)
            return value.index_select(0, rows)

        layers = tuple({name: gather(value) for name, value in layer.items()} for layer in self.layers)
        slots = self.slot_ids.index_select(0, rows)
        if self.shared_rows:
            # A private fork must not expose columns belonging only to
            # another owner. Its active columns retain the same order.
            absent = (slots < 0).repeat_interleave(self.patches_per_tile, dim=1)
            for layer in layers:
                for value in layer.values():
                    value.masked_fill_(absent[:, None, :, None], 0)
        return type(self)(
            self.owner, layers, self.tile_mask.index_select(0, rows), slots,
            self.patches_per_tile, self.revision, decode_only=self.decode_only,
        )

    def _for_continuation(self, route: Tensor):
        """Build a restricted visual snapshot without retaining the input bank.

        Keep slot coordinates relative to the original image grid. The new
        tile mask counts precisely the retained logical occurrences, even
        when several of them share the same physical key and value.
        """
        plan = plan_decode_tiles(route, index=self.tile_index, broadcast=self.shared_rows)
        if plan is None:
            return None, None
        slots = plan.remap_slots(self.slot_ids)
        # Reserve column zero as a padding sink. A padded slot must never
        # overwrite the valid flag belonging to the first physical tile.
        mask = self.tile_mask.new_zeros(len(slots), self.tile_mask[0].numel() + 1)
        mask.scatter_(1, slots + 1, True)
        active = mask[:, 1:].reshape_as(self.tile_mask)
        layers = tuple(
            {name: plan.gather(value, self.patches_per_tile) for name, value in layer.items()}
            for layer in self.layers
        )
        memory = type(self)(
            self.owner, layers, active, slots, self.patches_per_tile, self.revision,
            tile_index=plan.index, decode_only=True,
        )
        return memory, plan.visible

    def route(self, mask: Tensor):
        """Move a [batch, text, images, tiles] mask into compact tile order."""
        if self.decode_only:
            raise ValueError("Decode-only visual memory cannot route a new prompt")
        if (mask.ndim != 4 or mask.shape[0] != len(self.tile_mask) or mask.shape[2:] != self.tile_mask.shape[1:]
                or mask.device != self.tile_mask.device or not ((mask == 0) | (mask == 1)).all()):
            raise ValueError("Invalid cross-attention mask geometry or values")
        if (mask.bool() & ~self.tile_mask[:, None]).any():
            raise ValueError("A text position cannot attend to absent image tiles")
        index = self.slot_ids[:, None, :].expand(-1, mask.size(1), -1)
        return mask.bool().flatten(2).gather(2, index.clamp_min(0)) & (index >= 0)


@dataclass(frozen=True)
class MllamaCache(MultimodalCache):
    """Text KV plus a fixed memory and the last valid image routing decision."""

    memory: MllamaVisionMemory | None
    last_route: Tensor | None
    revision: tuple

    def __post_init__(self):
        super().__post_init__()
        if (self.last_route is None) != (self.memory is None):
            raise ValueError("Image routes and visual memory must be present together")
        if self.memory is not None and (
            self.last_route.shape != self.memory.slot_ids.shape or self.last_route.dtype != torch.bool
            or len(self.last_route) != self.kv.batch_size or self.last_route.device != self.key_mask.device
        ):
            raise ValueError("Snapshot routing metadata disagrees with the stored visual slots")

    @property
    def nbytes(self):
        extra = self.memory.nbytes + _bytes(self.last_route) if self.memory is not None else 0
        return super().nbytes + extra

    @torch.no_grad()
    def compact_for_decode(self) -> "MllamaCache":
        """Retain exactly the visual keys reachable by future text appends.

        A cached Mllama suffix cannot introduce images or override the last
        route. Historical information already encoded in self-attention KV
        must survive. Share that immutable text state and allocate fresh
        visual buffers once, outside the token loop.

        This is an inference operation. Keep the original memory for later
        image questions or release it to realize the persistent savings.
        Calling this method again on the result is a no-op.
        """
        if self.memory is None or self.memory.decode_only:
            return self
        memory, route = self.memory._for_continuation(self.last_route)
        return type(self)(self.kv, self.key_mask, self.next_position, memory, route, self.revision)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Protect text KV, immutable vision KV and per-request image routing."""
        super().record_stream(stream)
        if self.memory is not None:
            self.last_route.record_stream(stream)
            self.memory.tile_mask.record_stream(stream)
            self.memory.slot_ids.record_stream(stream)
            if self.memory.tile_index is not None:
                self.memory.tile_index.ids.record_stream(stream)
            for layer in self.memory.layers:
                for tensor in layer.values():
                    tensor.record_stream(stream)

    def select(self, rows: Tensor):
        """Fork self and cross KV together for ordinary independent decoding."""
        rows = _indices(rows, self.key_mask.device, self.kv.batch_size)
        return type(self)(
            self.kv.select(rows), self.key_mask.index_select(0, rows), self.next_position.index_select(0, rows),
            self.memory.select(rows) if self.memory is not None else None,
            self.last_route.index_select(0, rows) if self.last_route is not None else None,
            self.revision,
        )
