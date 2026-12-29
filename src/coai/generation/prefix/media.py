"""Bounded staging of dense, already validated frame batches for content keys.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://pytorch.org/docs/stable/generated/torch.Tensor.cpu.html

The scalar block_identity routine is the format authority. Only the number
of transfers changes here. The raw pixel and normalized boolean mask digests
remain separate so that the existing trie and projection keys are reusable.
"""

from hashlib import sha256

import torch
from torch import Tensor

from .plan import block_identity
from .profiling import measured


def _prototype(kind, grid, tensor):
    """Precompute the common empty-token header for a dense batch."""
    digest = sha256()
    digest.update(repr((kind, 0, grid)).encode("ascii"))
    digest.update(repr((str(tensor.dtype), tuple(tensor.shape[1:]))).encode("ascii"))
    return digest


@measured("media_stage")
def _stage(batch):
    # Reinterpret after making the axis order canonical. Conversion to a
    # floating numpy dtype could change signed zero or NaN payload bits.
    host = batch.detach().contiguous().view(torch.uint8).reshape(-1).cpu()
    try:
        return memoryview(host.numpy())
    except (RuntimeError, ImportError):
        return None


def _finish(prototype, buffer, index, stride):
    digest = prototype.copy()
    start = index * stride
    digest.update(buffer[start:start + stride])
    return digest.digest()


@measured("fingerprint", host_only=True)
def image_identities(pixels: Tensor, masks: Tensor | None, slots: list[int], staging_bytes: int,
                     *, projection: bool = False):
    """Hash a row in slot order with at most one chunk live on the host.

    Slots are strictly increasing nonzero input indices, computed by the
    model's normal validation. Skip padding between live runs. Oversized
    individual frames fall back to the scalar format path. This bound
    applies to raw staging, independently of persistent prefix allocations.
    """
    if not slots:
        return []
    # ProjectedInput.image hashes CHW, whereas the original masked-image
    # protocol hashes HW and optionally appends a separate mask digest.
    if projection and masks is not None:
        raise ValueError("Projected crop identities do not take pixel masks")
    kind = "projection" if projection else "image"
    grid = tuple(pixels.shape[1:]) if projection else tuple(pixels.shape[-2:])
    pixel_bytes = pixels[0].numel() * pixels.element_size()
    mask_bytes = 0 if masks is None else masks[0].numel()
    limit = staging_bytes // (pixel_bytes + mask_bytes)
    pixel_header = _prototype(kind, grid, pixels)
    mask_header = _prototype("pixel_mask", (), masks) if masks is not None else None
    keys = []
    while len(keys) < len(slots):
        start = slots[len(keys)]
        count = 1
        while (count < limit and len(keys) + count < len(slots)
               and slots[len(keys) + count] == start + count):
            count += 1
        block = slice(start, start + count)
        data = _stage(pixels[block]) if limit else None
        mask = _stage(masks[block]) if masks is not None and limit else None
        if data is None or (masks is not None and mask is None):
            # Optional NumPy is unavailable, or one frame exceeds the
            # staging budget. Preserve the scalar fallback for either case.
            for index in range(start, start + count):
                key = block_identity([], kind=kind, grid=grid, pixels=pixels[index])
                if masks is not None:
                    key += block_identity([], kind="pixel_mask", pixels=masks[index])
                keys.append(key)
        else:
            for index in range(count):
                key = _finish(pixel_header, data, index, pixel_bytes)
                if mask is not None:
                    key += _finish(mask_header, mask, index, mask_bytes)
                keys.append(key)
        del data, mask
    return keys
