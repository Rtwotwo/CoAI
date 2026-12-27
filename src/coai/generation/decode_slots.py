"""Fixed-capacity, single-stream request histories for dense multimodal decode.

Each request has one writer. Keep the old slots until all groups succeed.
Retrying from a parent overwrites its tail and invalidates all descendants
and their borrowed views. The parent and shorter prefixes remain readable.
The caller orders all reads and writes on the same stream.

https://docs.pytorch.org/docs/stable/tensor_view.html
https://docs.pytorch.org/docs/stable/generated/torch.stack.html
https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..cache_utils import DecoderCache
from .multimodal import MultimodalCache
from .prefix.store import _layer_views, _planes


def _checked_planes(cache: MultimodalCache, batch: int) -> tuple[Tensor, ...]:
    """Accept only complete, homogeneous K/V histories with no auxiliary state."""
    if type(cache) is not MultimodalCache or type(cache.kv) is not DecoderCache:
        raise ValueError("Expected a dense MultimodalCache")
    kv = cache.kv
    if kv.owner is None or kv.batch_size != batch or kv.length < 1:
        raise ValueError("Expected an owned, nonempty history with the requested batch size")
    planes = _planes(kv)
    if planes is None:
        raise ValueError("Expected homogeneous full-history key and value tensors")
    first = planes[0]
    if (first.size(0) != batch or not first.size(1) or not first.size(3)
            or first.device != cache.key_mask.device or first.is_meta or not first.is_floating_point()
            or any(x.layout != torch.strided or x.requires_grad for x in planes)):
        raise ValueError("Expected dense floating-point inference KV aligned with cache metadata")
    return planes


def _history(slab: Tensor, length: int) -> Tensor:
    # Each new token occupies a contiguous [2 * layers, heads, head_dim]
    # block. Expose [planes, batch, heads, time, head_dim] without a copy.
    return slab[:length].movedim(0, 2).unsqueeze(1)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class DecodeSlot:
    """An immutable prefix length and rotary cursor over private request storage."""

    length: int
    _owner: object
    _slab: Tensor
    _valid: Tensor
    _cursor: Tensor

    @classmethod
    @torch.inference_mode()
    def capture(cls, cache: MultimodalCache, *, capacity: int) -> "DecodeSlot":
        """Own one unpadded prompt, including rows sliced out of a larger batch."""
        planes = _checked_planes(cache, 1)
        if type(capacity) is not int or capacity < cache.length:
            raise ValueError("Slot capacity must be an integer covering the prompt")
        if not cache.key_mask.all():
            raise ValueError("Capture requires a single unpadded row")
        first = planes[0]
        slab = first.new_empty(capacity, len(planes), first.size(1), first.size(3))
        torch.stack(planes, out=_history(slab, cache.length))
        valid = cache.key_mask.new_ones((1, capacity))
        return cls(cache.length, cache.kv.owner, slab, valid, cache.next_position.clone())

    @property
    def capacity(self) -> int:
        return self._slab.size(0)

    @property
    def kv_bytes(self) -> int:
        """Reserved key and value bytes, including unused columns."""
        return self._slab.untyped_storage().nbytes()

    def view(self) -> MultimodalCache:
        """Borrow this prefix. Treat all returned tensors as read-only."""
        layers = _layer_views(_history(self._slab, self.length))
        kv = DecoderCache(self._owner, self.length, 1, layers)
        return MultimodalCache(kv, self._valid[:, :self.length], self._cursor)


def _check_batch(slots: Sequence[DecodeSlot]) -> None:
    if not slots or not all(isinstance(slot, DecodeSlot) for slot in slots):
        raise ValueError("Expected a nonempty sequence of decode slots")
    first = slots[0]
    ref = first._slab
    for slot in slots[1:]:
        slab = slot._slab
        if (slot._owner is not first._owner or slab.shape[1:] != ref.shape[1:]
                or slab.dtype != ref.dtype or slab.device != ref.device):
            raise ValueError("Slots must share decoder owner, KV geometry, dtype and device")


@torch.no_grad()
def pack_slots(slots: Sequence[DecodeSlot]) -> MultimodalCache:
    """Left-pad in caller order. A singleton borrows its slot's read-only view."""
    _check_batch(slots)
    if len(slots) == 1:
        return slots[0].view()

    first = slots[0]
    width = max(slot.length for slot in slots)
    _, planes, heads, dim = first._slab.shape
    packed = first._slab.new_empty(planes, len(slots), heads, width, dim)
    mask = first._valid.new_ones(len(slots), width)
    for i, slot in enumerate(slots):
        pad = width - slot.length
        if pad:
            packed[:, i, :, :pad].zero_()
            mask[i, :pad].zero_()
        packed[:, i:i + 1, :, pad:].copy_(_history(slot._slab, slot.length))
    kv = DecoderCache(first._owner, width, len(slots), _layer_views(packed))
    return MultimodalCache(kv, mask, torch.cat([slot._cursor for slot in slots]))


# Both writes run in inference mode even if only capture's caller enabled it.
@torch.inference_mode()
def append_slots(slots: Sequence[DecodeSlot], updated: MultimodalCache) -> tuple[DecodeSlot, ...]:
    """Publish one valid decode column per row without modifying any input prefix.

    Supply the result of decoding pack_slots(slots) in the same order. The
    decoder owns the new cursors. Never retain a view of its batch storage.
    """
    _check_batch(slots)
    if len(slots) > 1 and len({slot._slab.data_ptr() for slot in slots}) != len(slots):
        raise ValueError("Cannot append twice to the same request storage")
    if any(slot.length >= slot.capacity for slot in slots):
        raise ValueError("Decode slot capacity exhausted")

    planes = _checked_planes(updated, len(slots))
    first = slots[0]
    ref = first._slab
    key = planes[0]
    if (updated.kv.owner is not first._owner or updated.length != max(s.length for s in slots) + 1
            or (len(planes), key.size(1), key.size(3)) != ref.shape[1:]
            or key.dtype != ref.dtype or key.device != ref.device):
        raise ValueError("Updated cache does not match the packed slots plus one token")
    if not updated.key_mask[:, -1].all():
        raise ValueError("Expected one valid new token for every row")

    columns = [plane.select(2, -1) for plane in planes]
    result = []
    for i, slot in enumerate(slots):
        torch.stack([column[i] for column in columns], out=slot._slab[slot.length])
        cursor = updated.next_position[i:i + 1].clone()
        result.append(replace(slot, length=slot.length + 1, _cursor=cursor))
    return tuple(result)
