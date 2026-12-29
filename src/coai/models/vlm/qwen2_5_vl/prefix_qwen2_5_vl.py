"""Qwen2.5-VL prefix planning with independently reusable temporal groups.

https://arxiv.org/abs/2502.13923
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

The Conv3d patch stem consumes disjoint groups of adjacent frames. Both
windowed and global vision blocks operate inside one temporal group. Thus
the vision tower can reuse a group's output after a video edit. The text
tower sees the entire timed grid, so its cache boundary always encloses
the complete clip, including the closing marker.
"""

from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from torch import Tensor

from ....generation.prefix.features import ProjectedInput, ProjectionStore
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)
from ..qwen3_vl.position import read_grid
from .position import parse_media


@dataclass(frozen=True, kw_only=True)
class _MediaBlock(PrefixBlock):
    """Store input views only for the duration of one request."""

    seconds: int
    groups: tuple[ProjectedInput, ...]


@dataclass(frozen=True)
class _TimedRow(PrefixRow):
    """Restore only the remaining intervals in the original video order."""

    def suffix(self, matched):
        inputs = super().suffix(matched)
        if "video_grid_thw" in inputs:
            inputs["second_per_grid_ts"] = [b.seconds for b in self.blocks[matched:] if b.kind == "video"]
        return inputs


def _unpack(prompt, config, device, kind):
    name = "pixel_values" if kind == "image" else "pixel_values_videos"
    grid = prompt.get(kind + "_grid_thw")
    pixels = prompt.get(name)
    if (grid is None) != (pixels is None):
        raise ValueError("Provide packed pixels and their grid together")
    if grid is None:
        return [], ()
    if not isinstance(grid, Tensor) or not isinstance(pixels, Tensor):
        raise ValueError("Expected tensor grids and packed pixel tensors")
    layout = read_grid(grid, config.spatial_merge_size, image=kind == "image")
    sizes = [math.prod(shape) for shape in layout]
    if (pixels.device != device or not pixels.is_floating_point()
            or pixels.shape != (sum(sizes), config.patch_width)):
        raise ValueError("Packed pixels must match their grid, patch width and model device")
    return layout, pixels.split(sizes)


def _media_block(tokens, span, pixels, content=None):
    """Use one digest per processed temporal group in both cache levels.

    The group geometry prevents equal byte strings from colliding across
    different spatial layouts. The parent digest includes group order,
    modality, token delimiters, geometry and the effective time interval.
    Repetition is intentional. Two equal groups occupy two distinct slots.
    """
    _, h, w = span.grid
    shape = (1, h, w)
    # Fingerprinting is host-side. Stage a contiguous clip in one transfer
    # instead of synchronizing the GPU separately for every temporal group.
    # Views used for encoding must stay on the model's original device.
    if content is not None:
        if span.kind != "image" or span.grid[0] != 1:
            raise ValueError("Only single-image projection identities can be reused")
        groups = (ProjectedInput(pixels, shape, content),)
    else:
        raw = pixels.detach().contiguous().cpu()
        groups = tuple(
            ProjectedInput(piece, shape, block_identity([], kind=span.kind, grid=shape, pixels=host))
            for piece, host in zip(pixels.split(h * w), raw.split(h * w), strict=True)
        )
    identity = sha256(block_identity(
        tokens[span.start:span.stop], kind=span.kind, grid=(*span.grid, span.seconds)
    ))
    for item in groups:
        identity.update(item.identity)
    grid = torch.tensor([span.grid], dtype=torch.long, device="cpu")
    return _MediaBlock(span.stop, identity.digest(), span.kind, pixels, grid,
                       seconds=span.seconds, groups=groups)


def prefix_rows(model, prompt, block_size, *, device=None, image_hints=None):
    """Validate every input before lookup, including a potential exact hit."""
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw",
               "pixel_values_videos", "video_grid_thw", "second_per_grid_ts", "seconds_per_grid_ts"}
    if "input_ids" not in prompt or prompt.keys() - allowed:
        raise ValueError("Cache only complete unlabelled Qwen2.5-VL processor inputs")
    config = model.config
    if device is None:
        device = model.embedding.weight.device
    host, valid, _, physical = prompt_metadata(prompt, device)
    if ((host < 0) | (host >= config.vocab_size)).any():
        raise ValueError("Expected in-vocabulary IDs")
    # Removing holes is exact for global attention. A hole inside a local
    # window changes which earlier keys the next query can see.
    if "sliding_attention" in config.text_config.layer_types and ((~valid) & valid.long().cumsum(1).bool()).any():
        raise ValueError("Use left padding with local-window prefix reuse")
    ids = prompt["input_ids"]
    images, image_pixels = _unpack(prompt, config.vision_config, ids.device, "image")
    videos, video_pixels = _unpack(prompt, config.vision_config, ids.device, "video")
    rows = [tokens[mask].tolist() for tokens, mask in zip(host, valid, strict=True)]
    spans = parse_media(config, rows, images, videos,
                        prompt.get("second_per_grid_ts"), prompt.get("seconds_per_grid_ts"))
    result = []
    for i, (tokens, media) in enumerate(zip(rows, spans, strict=True)):
        compact = ids[i, -len(tokens):] if valid[i, -len(tokens):].all() else ids[i, physical[i]]
        blocks = []
        start = 0
        for span in media:
            _add_text(blocks, tokens, start, span.start, block_size)
            packed = image_pixels if span.kind == "image" else video_pixels
            content = prepared_identity(image_hints, span.start, span.stop)
            blocks.append(_media_block(tokens, span, packed[span.item], content))
            start = span.stop
        _add_text(blocks, tokens, start, len(tokens), block_size)
        result.append(_TimedRow(compact, tuple(blocks)))
    return result, physical


def _add_text(blocks, tokens, start, stop, block_size):
    for first in range(start, stop, block_size):
        end = min(stop, first + block_size)
        blocks.append(PrefixBlock(end, block_identity(tokens[first:end])))


def cached_inputs(visual, row, matched, features: ProjectionStore, namespace):
    """Batch unique missed groups and assemble original grids for text positions."""
    merge_area = visual.config.spatial_merge_size ** 2

    def encode(missing):
        grids = torch.tensor([group.grid for group in missing], dtype=torch.long, device="cpu")
        pixels = torch.cat([group.pixels for group in missing]) if len(missing) > 1 else missing[0].pixels
        output = visual(pixels, grids)
        return output.split([math.prod(group.grid) // merge_area for group in missing])

    start = row.blocks[matched - 1].stop if matched else 0
    inputs = {"input_ids": row.ids[None, start:]}
    for kind in ("image", "video"):
        blocks = [b for b in row.blocks[matched:] if b.kind == kind]
        if not blocks:
            continue
        groups = [group for block in blocks for group in block.groups]
        inputs[kind + "_features"] = features.project(namespace, groups, encode)
        inputs[kind + "_grid_thw"] = torch.cat([block.grid for block in blocks])
        if kind == "video":
            inputs["second_per_grid_ts"] = [block.seconds for block in blocks]
    return inputs
