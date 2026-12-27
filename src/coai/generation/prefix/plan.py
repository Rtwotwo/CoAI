"""Prompt plans for multimodal prefix caching.

Sources
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://arxiv.org/abs/2312.07104

Every lookup uses a namespace, a parent block, and a block identity.
Media content participates in that identity even when all corresponding
placeholder tokens happen to be identical.
"""

from array import array
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

import torch
from torch import Tensor

from .profiling import measured, record_fingerprint


@measured("fingerprint", host_only=True)
def block_identity(tokens: list[int], *, kind: str = "text", grid: tuple[int, ...] = (),
                   pixels: Tensor | None = None) -> bytes:
    """Fingerprint a validated segment including its exact preprocessed pixels.

    Consume the contiguous byte representation to support BF16 without a
    numeric conversion. Host hashing includes a device transfer on CUDA.
    These digests are local cache keys and are never serialized.
    """
    digest = sha256()
    digest.update(repr((kind, len(tokens), grid)).encode("ascii"))
    digest.update(array("q", tokens))
    if pixels is not None:
        record_fingerprint(kind, pixels)
        digest.update(repr((str(pixels.dtype), tuple(pixels.shape))).encode("ascii"))
        raw = pixels.detach().contiguous().view(torch.uint8).flatten().cpu()
        try:
            view = memoryview(raw.numpy())
        except (RuntimeError, ImportError):
            # NumPy is optional. Keep the fallback's Python list bounded.
            for part in raw.split(65536):
                digest.update(bytes(part.tolist()))
        else:
            digest.update(view)
    return digest.digest()


def prepared_identity(image_hints, start, stop):
    """Resolve one projection key for an owned, unpadded CPU request.

    Only the scheduler's private CPU planning path supplies hints. The
    native parser still determines every boundary. A shifted image may
    reuse its projection identity, never a position-bound attention key.
    The scheduler also verifies final grid and pixel offsets before it
    publishes any page layout.
    """
    if not image_hints:
        return None
    span = image_hints.get(start)
    if span is None:
        return None
    if span.start != start or span.stop != stop:
        raise ValueError("Prepared image boundary disagrees with the native parser")
    return span.identity


def prompt_metadata(prompt, device):
    """Stage short metadata tensors together with CPU-side cache planning.

    Segment identities already require the token IDs on the host. Running
    validation on these copies avoids a GPU round trip per scalar assertion
    or grid. Image tensors and decoder state stay on the original device.
    Only call this at the serving boundary, outside training and decoding.
    """
    ids = prompt["input_ids"]
    if (not isinstance(ids, Tensor) or ids.ndim != 2 or not ids.numel()
            or ids.device != device or ids.dtype not in (torch.long, torch.int32)):
        raise ValueError("Expected integer prompt IDs on the model device")
    mask = prompt.get("attention_mask")
    types = prompt.get("token_type_ids")
    for tensor in (mask, types):
        if tensor is not None and (not isinstance(tensor, Tensor) or tensor.device != device
                                   or tensor.shape != ids.shape):
            raise ValueError("Expected aligned prompt metadata on the input device")
    tokens = ids.detach().cpu()
    if mask is None:
        valid = torch.ones_like(tokens, dtype=torch.bool)
    else:
        valid = mask.detach().cpu()
        if valid.dtype != torch.bool and not ((valid == 0) | (valid == 1)).all():
            raise ValueError("Expected a binary attention mask")
        valid = valid.bool()
    if not valid.any(1).all():
        raise ValueError("Each prefix must contain a visible token")
    physical = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
    return tokens, valid, None if types is None else types.detach().cpu(), physical


@dataclass(frozen=True)
class PrefixBlock:
    """An end-exclusive boundary in the compact prompt and its lookup data."""

    stop: int
    identity: bytes
    kind: Literal["text", "image", "video"] = "text"
    pixels: Tensor | None = None
    grid: Tensor | None = None
    media_count: int = 1


@dataclass(frozen=True)
class PrefixRow:
    """A short-lived view of an unpadded prompt, discarded after prefill."""

    ids: Tensor
    blocks: tuple[PrefixBlock, ...]

    def suffix(self, matched: int) -> dict[str, Tensor]:
        """Repack just the unseen suffix in the original per-modality order."""
        start = self.blocks[matched - 1].stop if matched else 0
        inputs = {"input_ids": self.ids[None, start:]}
        for kind, name in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            media = [b for b in self.blocks[matched:] if b.kind == kind]
            if media:
                inputs[name] = torch.cat([x.pixels for x in media]) if len(media) > 1 else media[0].pixels
                if media[0].grid is not None:
                    inputs[kind + "_grid_thw"] = torch.cat([x.grid for x in media])
        return inputs
