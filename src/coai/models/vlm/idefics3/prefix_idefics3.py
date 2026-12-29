"""Plan causal Idefics3 prefixes and reuse independent projected image views.

https://arxiv.org/abs/2408.12637
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ....generation.prefix.features import ProjectedInput, ProjectionStore
from ....generation.prefix.media import image_identities
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)


@dataclass(frozen=True)
class _Image(ProjectedInput):
    mask: Tensor | None


def _pack(images):
    """Build a single row in the same slot order for raw and projected misses."""
    inputs = {"pixel_values": torch.stack([image.pixels for image in images])[None]}
    if images[0].mask is not None:
        inputs["pixel_attention_mask"] = torch.stack([image.mask for image in images])[None]
    return inputs


@dataclass(frozen=True)
class _Row(PrefixRow):
    images: tuple[_Image, ...]

    def remaining(self, matched):
        start = self.blocks[matched - 1].stop if matched else 0
        consumed = sum(block.kind == "image" for block in self.blocks[:matched])
        return {"input_ids": self.ids[None, start:]}, self.images[consumed:]

    def suffix(self, matched):
        """Preserve the image axis and pixel masks when the feature budget is zero."""
        inputs, images = self.remaining(matched)
        if images:
            inputs.update(_pack(images))
        return inputs


def _image_slots(model, pixels, mask, counts, device, image_hints=None):
    """Mirror the tower's zero-padding rule before looking up any cached row."""
    if pixels is None:
        if mask is not None:
            raise ValueError("pixel_attention_mask requires pixel_values")
        if counts.any():
            raise ValueError("Image markers require pixel_values")
        return 0, [()] * len(counts)

    vision = model.config.vision_config
    if (not isinstance(pixels, Tensor) or pixels.ndim != 5 or not pixels.numel()
            or not pixels.is_floating_point() or pixels.device != device
            or len(pixels) != len(counts) or pixels.size(2) != vision.num_channels):
        raise ValueError("Expected pixel_values [batch, images, channels, height, width]")
    width = model.config.image_tokens_for_size(*pixels.shape[-2:])
    # Every registered singleton has already passed the cast-to-tower
    # zero-padding test and mask validation for this model revision.
    # Only the exact, fully covered row can skip the two canvas scans.
    # Mixed raw/registered rows still follow the complete checks below.
    if (image_hints and len(counts) == 1 and len(image_hints) == pixels.size(1)
            and counts.item() == width * pixels.size(1) and mask is not None
            and mask.dtype == torch.bool and mask.device == pixels.device
            and mask.shape == pixels.shape[:2] + pixels.shape[3:]):
        return width, [list(range(pixels.size(1)))]
    if mask is not None and (
        not isinstance(mask, Tensor) or mask.shape != pixels.shape[:2] + pixels.shape[3:]
        or mask.device != pixels.device or not ((mask == 0) | (mask == 1)).all()
    ):
        raise ValueError("Expected a binary pixel_attention_mask [batch, images, height, width]")

    dtype = model.vision_model.embeddings.patch_embedding.weight.dtype
    real = pixels.to(dtype).ne(0).any(dim=(2, 3, 4)).cpu()
    if not torch.equal(real.sum(1) * width, counts):
        raise ValueError("Image marker counts must match nonzero images in each row")
    return width, [row.nonzero(as_tuple=True)[0].tolist() for row in real]


def prefix_rows(
    model, prompt: dict[str, Tensor], block_size: int, *,
    staging_bytes: int = 0, device=None, image_hints=None,
):
    """Compact visible tokens and make each complete image an indivisible edge."""
    if "position_ids" in prompt:
        raise ValueError("Idefics3 prefix reuse does not support explicit position_ids")
    if "input_ids" not in prompt or prompt.keys() - {
        "input_ids", "attention_mask", "pixel_values", "pixel_attention_mask",
    }:
        raise ValueError("Cache only unlabelled Idefics3 processor prompts")
    if device is None:
        device = model.embedding.weight.device
    host, valid, _, physical = prompt_metadata(prompt, device)
    if ((host < 0) | (host >= model.config.vocab_size)).any():
        raise ValueError("Expected in-vocabulary prompt IDs")
    marker = model.image_token_id
    markers = host == marker
    if (markers & ~valid).any():
        raise ValueError("Image markers cannot occupy masked slots")
    pixels, masks = prompt.get("pixel_values"), prompt.get("pixel_attention_mask")
    width, slots = _image_slots(model, pixels, masks, markers.sum(1), device, image_hints)

    rows = []
    for row, indices in enumerate(slots):
        tokens = host[row, valid[row]].tolist()
        ids = prompt["input_ids"][row]
        compact = ids[-len(tokens):] if valid[row, -len(tokens):].all() else ids[physical[row]]
        blocks, images = [], []
        staged = None
        if indices and staging_bytes:
            row_masks = masks[row].bool() if masks is not None else None
            staged = image_identities(pixels[row], row_masks, indices, staging_bytes)
        start = 0
        while start < len(tokens):
            if tokens[start] == marker:
                stop = start + width
                if tokens[start:stop] != [marker] * width:
                    raise ValueError("Each image requires one contiguous block of markers")
                slot = indices[len(images)]
                image = pixels[row, slot]
                mask = None if masks is None else masks[row, slot].bool()
                grid = tuple(image.shape[-2:])
                identity = prepared_identity(image_hints, start, stop)
                if staged is not None:
                    identity = staged[len(images)]
                elif identity is None:
                    identity = block_identity([], kind="image", grid=grid, pixels=image)
                    # The same pixels can have distinct position buckets and
                    # tower attention when their valid rectangles differ.
                    if mask is not None:
                        identity += block_identity([], kind="pixel_mask", pixels=mask)
                images.append(_Image(image, grid, identity, mask))
                blocks.append(PrefixBlock(stop, identity, "image", pixels=image))
            else:
                stop = start + 1
                while stop < len(tokens) and stop - start < block_size and tokens[stop] != marker:
                    stop += 1
                blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop])))
            start = stop
        rows.append(_Row(compact, tuple(blocks), tuple(images)))
    return rows, physical


def cached_inputs(model, row: _Row, matched: int, features: ProjectionStore, namespace: str):
    """Encode unique misses and restore all occurrences in suffix order."""
    inputs, images = row.remaining(matched)
    if images:
        def encode(missing):
            return model.get_image_features(**_pack(missing)).unbind(0)

        packed = features.project(namespace, images, encode)
        inputs["image_hidden_states"] = packed.unflatten(0, (len(images), -1))
    return inputs
