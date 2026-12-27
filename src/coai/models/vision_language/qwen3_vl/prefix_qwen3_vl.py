"""Translate packed Qwen3-VL inputs into atomic media and text segments.

The public Qwen3-VL architecture uses time labels between video spans.
https://arxiv.org/abs/2511.21631
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
The tower constructs one attention sequence per temporal patch. Only the
text decoder joins those sequences in time. A group always includes all
spatial patches and all raw frames in one temporal convolution window.
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ....generation.prefix.features import ProjectedInput, ProjectionStore
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prepared_identity
from .position import parse_media, read_grid
from .vision import Qwen3VLVisionModel, VisualFeatures


@dataclass(frozen=True, kw_only=True)
class _MediaBlock(PrefixBlock):
    """Keep the independent tower input alongside the timestamp-sensitive KV key."""

    projection: ProjectedInput


def _unpack(prompt, cfg, kind, device):
    name = "pixel_values" if kind == "image" else "pixel_values_videos"
    grid = prompt.get(kind + "_grid_thw")
    pixels = prompt.get(name)
    if (grid is None) != (pixels is None):
        raise ValueError("Supply pixels and grid together for each modality")
    layout = read_grid(grid, cfg.spatial_merge_size, image=kind == "image")
    if not layout:
        return [], []
    counts = [math.prod(item) for item in layout]
    if (pixels.shape != (sum(counts), cfg.patch_width) or pixels.device != device
            or not pixels.is_floating_point()):
        raise ValueError("Packed pixels must match the vision grid, patch width and device")
    return layout, list(zip(pixels.split(counts), grid.split(1), strict=True))


def _group_blocks(tokens, spans, videos, packed_videos, add_text, blocks, cursor):
    """Index a complete video using frame-group boundaries after validation.

    Copy each packed clip to the host once for hashing. The tower receives
    views of the original device tensor. No cache entry retains these views.
    A different clip length may share the same opening groups. Media counts
    come from the current request's closing group, even on an exact hit.
    """
    slot = spans[0].item
    time, height, width = videos[slot]
    pixels, _ = packed_videos[slot]
    geometry = (1, height, width)
    grid = torch.tensor([geometry], dtype=torch.long, device="cpu")
    host = pixels.detach().contiguous().cpu()
    area = height * width
    for span in spans:
        add_text(cursor, span.start)
        start = span.frame * area
        content = block_identity([], kind="video_group", grid=geometry, pixels=host.narrow(0, start, area))
        group = pixels.narrow(0, start, area)
        projection = ProjectedInput(group, geometry, content)
        # Parent edges carry every preceding label, even empty or repeated ones.
        digest = content + block_identity(tokens[span.start:span.stop])
        blocks.append(_MediaBlock(
            span.stop, digest, "video", group, grid, media_count=int(span.frame + 1 == time),
            projection=projection,
        ))
        cursor = span.stop
    return cursor


def prefix_rows(
    backbone, prompt: dict[str, Tensor], block_size: int, *,
    video_groups: bool = False, device=None, image_hints=None,
) -> tuple[list[PrefixRow], Tensor]:
    """Strip padding for lookup, validating even inputs that yield exact hits."""
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw",
               "pixel_values_videos", "video_grid_thw"}
    if "input_ids" not in prompt or set(prompt) - allowed:
        raise ValueError("Prefix reuse requires a complete unlabelled processor prompt")
    ids = prompt["input_ids"]
    cfg = backbone.config
    if device is None:
        device = backbone.embedding.weight.device
    if (ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.long)
            or ids.device != device):
        raise ValueError("Expected integer prompt IDs on the model device")
    valid = backbone._valid(ids, prompt.get("attention_mask"), None)
    if not valid.any(1).all() or ((ids < 0) | (ids >= cfg.vocab_size)).any():
        raise ValueError("Each row needs a valid prompt with in-vocabulary IDs")
    images, packed_images = _unpack(prompt, cfg.vision_config, "image", ids.device)
    videos, packed_videos = _unpack(prompt, cfg.vision_config, "video", ids.device)
    compact = [x[mask] for x, mask in zip(ids, valid, strict=True)]
    rows = [x.tolist() for x in compact]
    spans = parse_media(cfg, rows, images, videos)
    result = []
    for row, media in enumerate(spans):
        tokens = rows[row]
        blocks = []

        def add_text(first, stop):
            for start in range(first, stop, block_size):
                end = min(stop, start + block_size)
                blocks.append(PrefixBlock(end, block_identity(tokens[start:end])))

        cursor = 0
        for ordinal, span in enumerate(media):
            if video_groups and span.kind == "video":
                if span.frame == 0:
                    count = videos[span.item][0]
                    cursor = _group_blocks(
                        tokens, media[ordinal:ordinal + count], videos, packed_videos, add_text, blocks, cursor,
                    )
                continue
            layout, packed = ((images, packed_images) if span.kind == "image" else (videos, packed_videos))
            grid = layout[span.item]
            if span.frame == 0:
                add_text(cursor, span.start)
                cursor = span.start
            if span.frame + 1 == grid[0]:
                pixels, geometry = packed[span.item]
                # Hash packed pixels once. Only the language path sees timestamps.
                content = None
                if span.kind == "image":
                    content = prepared_identity(image_hints, cursor, span.stop)
                if content is None:
                    content = block_identity([], kind=span.kind, grid=grid, pixels=pixels)
                projection = ProjectedInput(pixels, grid, content)
                digest = content + block_identity(tokens[cursor:span.stop])
                blocks.append(_MediaBlock(span.stop, digest, span.kind, pixels, geometry, projection=projection))
                cursor = span.stop
        add_text(cursor, len(tokens))
        result.append(PrefixRow(compact[row], tuple(blocks)))
    return result, valid


def cached_inputs(
    visual: Qwen3VLVisionModel, row: PrefixRow, matched: int, features: ProjectionStore, namespace: str,
) -> dict[str, Tensor | VisualFeatures]:
    """Resolve only the suffix's complete media items, in order within each modality."""
    cfg = visual.config
    levels = 1 + len(cfg.deepstack_visual_indexes)
    area = cfg.spatial_merge_size ** 2

    def encode(items: list[ProjectedInput]):
        grids = [item.grid for item in items]
        pixels = torch.cat([item.pixels for item in items]) if len(items) > 1 else items[0].pixels
        output = visual(pixels, torch.tensor(grids, dtype=torch.long))
        # Adjacent rows hold one token's final embedding and ordered DeepStack
        # taps. Concatenating variable-size items preserves this grouping.
        packed = torch.stack((output.embeddings, *output.residuals), dim=1).flatten(0, 1)
        return packed.split([math.prod(grid) // area * levels for grid in grids])

    start = row.blocks[matched - 1].stop if matched else 0
    inputs: dict[str, Tensor | VisualFeatures] = {"input_ids": row.ids[None, start:]}
    media = [block for block in row.blocks[matched:] if isinstance(block, _MediaBlock)]
    for kind in ("image", "video"):
        items = [block.projection for block in media if block.kind == kind]
        if not items:
            continue
        packed = features.project(namespace, items, encode)
        count = sum(math.prod(item.grid) // area for item in items)
        if (packed.shape != (count * levels, cfg.out_hidden_size)
                or packed.device != row.ids.device or not packed.is_floating_point()):
            raise ValueError("Invalid cached Qwen3-VL projection for the supplied grids")
        embeddings, *residuals = packed.unflatten(0, (count, levels)).unbind(1)
        inputs[kind + "_features"] = VisualFeatures(embeddings, tuple(residuals))
        # read_grid consumes host metadata. Reuse the validated tuples without
        # copying device grids back to the host a second time on a cache hit.
        inputs[kind + "_grid_thw"] = torch.tensor([item.grid for item in items], dtype=torch.long, device="cpu")
    return inputs
