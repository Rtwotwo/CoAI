"""Translate packed Qwen3-VL inputs into atomic media and text segments.

The public Qwen3-VL architecture uses time labels between video spans.
https://arxiv.org/abs/2511.21631
The caching strategy here keeps every complete video together so a hit
can never split the vision tower input in the middle of a temporal group.
"""

import math

import torch
from torch import Tensor

from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity
from .position import parse_media, read_grid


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


def prefix_rows(backbone, prompt: dict[str, Tensor], block_size: int) -> tuple[list[PrefixRow], Tensor]:
    """Strip padding for lookup, validating even inputs that yield exact hits."""
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw",
               "pixel_values_videos", "video_grid_thw"}
    if "input_ids" not in prompt or set(prompt) - allowed:
        raise ValueError("Prefix reuse requires a complete unlabelled processor prompt")
    ids = prompt["input_ids"]
    cfg = backbone.config
    if (ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.long)
            or ids.device != backbone.embedding.weight.device):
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
        for span in media:
            layout, packed = ((images, packed_images) if span.kind == "image" else (videos, packed_videos))
            grid = layout[span.item]
            if span.frame == 0:
                add_text(cursor, span.start)
                cursor = span.start
            if span.frame + 1 == grid[0]:
                pixels, geometry = packed[span.item]
                digest = block_identity(tokens[cursor:span.stop], kind=span.kind, grid=grid, pixels=pixels)
                blocks.append(PrefixBlock(span.stop, digest, span.kind, pixels, geometry))
                cursor = span.stop
        add_text(cursor, len(tokens))
        result.append(PrefixRow(compact[row], tuple(blocks)))
    return result, valid
