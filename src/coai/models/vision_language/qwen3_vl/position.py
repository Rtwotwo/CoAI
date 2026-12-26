"""Multimodal position indexing for dense Qwen3-VL.

Source https://arxiv.org/abs/2511.21631
Layout https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py

Physical slots determine causal visibility. The next rotary coordinate
depends on the maximum occupied extent of each merged grid. A padded
batch therefore has one shared physical width and one cursor per row.
"""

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
    image_index = video_index = frame = 0
    cursors = []
    image, video, start, end = config.media_ids
    # Parsing is limited to prefill. Suffix decoding advances cursors directly.
    for row in range(len(ids)):
        tokens = ids[row, valid[row]].tolist()
        chunks, offset, pos = [], 0, 0
        while offset < len(tokens):
            first = offset
            while offset < len(tokens) and tokens[offset] != start:
                if tokens[offset] in (image, video, end):
                    raise ValueError("Orphan visual placeholder or boundary")
                offset += 1
            if first < offset:
                length = offset - first
                chunks.append(torch.arange(pos, pos + length, device=ids.device).expand(3, -1))
                pos += length
            if offset == len(tokens):
                break
            if offset + 1 >= len(tokens):
                raise ValueError("Incomplete vision span")
            symbol = tokens[offset + 1]
            if symbol == image and image_index < len(images) and not frame:
                _, h, w = images[image_index]
                image_index += 1
            elif symbol == video and video_index < len(videos):
                frames, h, w = videos[video_index]
                frame += 1
                if frame == frames:
                    video_index += 1
                    frame = 0
            else:
                raise ValueError("Media order or count differs from the supplied grids")
            h, w = h // merge, w // merge
            stop = offset + 1 + h * w
            if (stop >= len(tokens) or tokens[stop] != end
                    or tokens[offset + 1:stop] != [symbol] * (h * w)):
                raise ValueError("Incorrect number of placeholders for this media span")
            index = torch.arange(h * w, device=ids.device)
            axes = torch.stack((torch.zeros_like(index), index // w, index % w))
            chunks.append(index.new_full((3, 1), pos))
            chunks.append(axes + pos + 1)
            pos += 1 + max(h, w)
            chunks.append(index.new_full((3, 1), pos))
            pos += 1
            offset = stop + 1
        if frame:
            raise ValueError("A video must finish in its original prompt row")
        positions[:, row, valid[row]] = torch.cat(chunks, dim=1)
        cursors.append(pos)
    if image_index != len(images) or video_index != len(videos):
        raise ValueError("Unused media grids")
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
