"""Multimodal position indexing for dense Qwen3-VL.

Source https://arxiv.org/abs/2511.21631
Layout https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py

Physical slots determine causal visibility. The next rotary coordinate
depends on the maximum occupied extent of each merged grid. A padded
batch therefore has one shared physical width and one cursor per row.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig


Grid = tuple[int, int, int]


def read_grid(grid: Tensor | None, merge: int, *, image: bool) -> list[Grid]:
    """Validate media geometry before allocating attention or interpolation tables."""
    if grid is None:
        return []
    if (grid.ndim != 2 or grid.size(1) != 3 or not grid.size(0)
            or grid.dtype not in (torch.int32, torch.long)):
        raise ValueError("Expected a nonempty integer grid with rows [time, height, width]")
    items = []
    for t, h, w in grid.tolist():
        if min(t, h, w) < 1 or h % merge or w % merge or (image and t != 1):
            raise ValueError("Invalid temporal or spatial grid for the chosen media type")
        items.append((t, h, w))
    return items


class MediaSpan(NamedTuple):
    """One complete wrapped frame group in a row of valid prompt tokens."""

    start: int
    stop: int
    kind: str
    item: int
    frame: int


def parse_media(
    config: Qwen3VLConfig, rows: list[list[int]], images: list[Grid], videos: list[Grid],
) -> list[list[MediaSpan]]:
    """Validate ordered spans once for both position indexing and cache planning.

    Offsets refer to tokens after stripping padding. Pixel rows are packed
    independently for each modality. Every group of a video must appear
    in one request, with optional text timestamps between groups.
    """
    image_index = video_index = 0
    image, video, start, end = config.media_ids
    plans = []
    merge = config.vision_config.spatial_merge_size
    for tokens in rows:
        spans = []
        offset = frame = 0
        while offset < len(tokens):
            if tokens[offset] != start:
                if tokens[offset] in (image, video, end):
                    raise ValueError("Orphan visual placeholder or boundary")
                offset += 1
                continue
            if offset + 1 >= len(tokens):
                raise ValueError("Incomplete vision span")
            symbol = tokens[offset + 1]
            if symbol == image and image_index < len(images) and not frame:
                kind, item, ordinal = "image", image_index, 0
                _, h, w = images[item]
                image_index += 1
            elif symbol == video and video_index < len(videos):
                kind, item, ordinal = "video", video_index, frame
                frames, h, w = videos[item]
                frame += 1
                if frame == frames:
                    video_index += 1
                    frame = 0
            else:
                raise ValueError("Media order or count differs from the supplied grids")
            count = h * w // (merge * merge)
            stop = offset + 1 + count
            if (stop >= len(tokens) or tokens[stop] != end
                    or tokens[offset + 1:stop] != [symbol] * count):
                raise ValueError("Incorrect number of placeholders for this media span")
            spans.append(MediaSpan(offset, stop + 1, kind, item, ordinal))
            offset = stop + 1
        if frame:
            raise ValueError("A video must finish in its original prompt row")
        plans.append(spans)
    if image_index != len(images) or video_index != len(videos):
        raise ValueError("Unused media grids")
    return plans


def multimodal_positions(
    config: Qwen3VLConfig, ids: Tensor, valid: Tensor, images: list[Grid], videos: list[Grid],
) -> tuple[Tensor, Tensor]:
    """Map complete media spans to [3, batch, length] and return the next cursor.

    Textual timestamps and boundary symbols advance all three axes together.
    Each video tubelet group has its own wrapped span. A single video cannot
    cross a row boundary. Matching only the batch-wide feature count would
    silently associate frames with the wrong example.
    """
    if not images and not videos:
        reserved = (ids == config.image_token_id) | (ids == config.video_token_id)
        if ((reserved | (ids == config.vision_start_token_id) | (ids == config.vision_end_token_id)) & valid).any():
            raise ValueError("Media symbols require matching pixel data and complete spans")
        linear = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
        return linear.unsqueeze(0).expand(3, -1, -1), valid.sum(1)

    positions = torch.ones(3, *ids.shape, dtype=torch.long, device=ids.device)
    merge = config.vision_config.spatial_merge_size
    cursors = []
    rows = [tokens[mask].tolist() for tokens, mask in zip(ids, valid, strict=True)]
    for row, spans in enumerate(parse_media(config, rows, images, videos)):
        chunks, offset, pos = [], 0, 0
        for span in spans:
            if span.start > offset:
                length = span.start - offset
                chunks.append(torch.arange(pos, pos + length, device=ids.device).expand(3, -1))
                pos += length
            _, h, w = (images if span.kind == "image" else videos)[span.item]
            h, w = h // merge, w // merge
            index = torch.arange(h * w, device=ids.device)
            axes = torch.stack((torch.zeros_like(index), index // w, index % w))
            chunks.append(index.new_full((3, 1), pos))
            chunks.append(axes + pos + 1)
            pos += 1 + max(h, w)
            chunks.append(index.new_full((3, 1), pos))
            pos += 1
            offset = span.stop
        if offset < len(rows[row]):
            length = len(rows[row]) - offset
            chunks.append(torch.arange(pos, pos + length, device=ids.device).expand(3, -1))
            pos += length
        positions[:, row, valid[row]] = torch.cat(chunks, dim=1)
        cursors.append(pos)
    return positions, ids.new_tensor(cursors, dtype=torch.long)


def interleaved_rope(
    positions: Tensor, config: Qwen3VLTextConfig, dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Choose the appropriate coordinate before computing each sinusoid.

    The base temporal axis also supplies unallocated high frequencies.
    Height starts at pair 1 and width at pair 2, each with stride three.
    Building one [batch, time, pairs] phase avoids three full trig tables.
    Reconstruct frequencies in FP32 even after a model-wide dtype cast.
    """
    device = positions.device
    pairs = config.head_dim // 2
    _, height, width = config.mrope_section
    axis = torch.zeros(pairs, dtype=torch.long, device=device)
    axis[1:3 * height:3] = 1
    axis[2:3 * width:3] = 2
    with torch.autocast(device_type=device.type, enabled=False):
        power = torch.arange(pairs, device=device, dtype=torch.float32) / pairs
        frequencies = 1. / (config.rope_theta ** power)
        selected = positions.permute(1, 2, 0).index_select(-1, axis)
        angle = selected.float() * frequencies
        phase = torch.cat((angle, angle), dim=-1).unsqueeze(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)
