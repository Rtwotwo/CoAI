"""Contiguous multimodal rotary bands and absolute video time for Qwen2.5-VL.

https://arxiv.org/abs/2502.13923
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

from typing import NamedTuple

import torch
from torch import Tensor

from ..qwen3_vl.position import read_grid
from .configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLTextConfig


def mrope(positions: Tensor, config: Qwen2_5_VLTextConfig, dtype: torch.dtype):
    """Assign each frequency pair to one axis before duplicating the head halves."""
    count = config.head_dim // 2
    exponent = torch.arange(count, dtype=torch.float32, device=positions.device) / count
    frequencies = (1. / (config.rope_theta ** exponent)).split(config.mrope_section)
    bands = [axis.float().unsqueeze(-1) * freq for axis, freq in zip(positions, frequencies, strict=True)]
    phase = torch.cat(bands, dim=-1).repeat(1, 1, 2).unsqueeze(1)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _intervals(seconds, count):
    if seconds is None:
        return [1] * count
    values = torch.as_tensor(seconds)
    if (values.shape != (count,) or values.dtype == torch.bool or values.is_complex()
            or not torch.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Provide one finite nonnegative interval in seconds per video")
    # Transformers 4.57.3 casts seconds to the integer temporal index dtype
    # before multiplying by tokens_per_second. This matters for fractional FPS.
    return values.long().tolist()


class MediaSpan(NamedTuple):
    """One complete wrapped item, with end-exclusive offsets in compact token space."""

    start: int
    stop: int
    kind: str
    item: int
    grid: tuple[int, int, int]
    seconds: int


def parse_media(config, rows, images, videos, second_per_grid_ts=None, seconds_per_grid_ts=None):
    """Match media to grids once, without allocating per-token position tensors.

    The prefix planner and direct path must accept exactly the same spans.
    In particular a clip occupies one wrapped run even when its temporal
    grid extends across many patch groups. Each modality has a separate
    item index shared by all rows, just like the processor's packed inputs.
    """
    if seconds_per_grid_ts is not None:
        if second_per_grid_ts is not None:
            raise ValueError("Supply only one video timing argument")
        second_per_grid_ts = seconds_per_grid_ts
    intervals = _intervals(second_per_grid_ts, len(videos))
    queues = {
        config.image_token_id: ("image", iter(enumerate(images))),
        config.video_token_id: ("video", iter(enumerate(videos))),
    }
    area = config.vision_config.spatial_merge_size ** 2
    groups = []
    for tokens in rows:
        spans = []
        i = 0
        while i < len(tokens):
            if tokens[i] not in config.media_ids:
                i += 1
                continue
            if tokens[i] != config.vision_start_token_id or i + 1 == len(tokens):
                raise ValueError("Expected a wrapped media placeholder span")
            symbol = tokens[i + 1]
            kind, queue = queues.get(symbol, (None, None))
            match = next(queue, None) if queue is not None else None
            if match is None:
                raise ValueError("Media order or count disagrees with the supplied grids")
            index, grid = match
            t, h, w = grid
            count = t * h * w // area
            end = i + 1 + count
            if (end >= len(tokens) or tokens[end] != config.vision_end_token_id
                    or tokens[i + 1:end] != [symbol] * count):
                raise ValueError("Invalid media placeholder span for the given grid")
            interval = intervals[index] if kind == "video" else 0
            if interval < 0 or (t - 1) * interval * config.vision_config.tokens_per_second >= 2 ** 63 - 1:
                raise ValueError("Video interval exceeds integer position range")
            spans.append(MediaSpan(i, end + 1, kind, index, grid, interval))
            i = end + 1
        groups.append(spans)
    if any(next(queue, None) is not None for _, queue in queues.values()):
        raise ValueError("Unused media grids remain after matching prompt rows")
    return groups


def positions_and_cursor(
    config: Qwen2_5_VLConfig, ids: Tensor, valid: Tensor, image_grid_thw=None,
    video_grid_thw=None, second_per_grid_ts=None, seconds_per_grid_ts=None,
) -> tuple[Tensor, Tensor]:
    """Return three position axes and the first unoccupied text coordinate."""
    if not valid.any(dim=1).all():
        raise ValueError("Each prompt must have at least one visible token")
    vision = config.vision_config
    merge = vision.spatial_merge_size
    images = read_grid(image_grid_thw, merge, image=True)
    videos = read_grid(video_grid_thw, merge, image=False)
    if not images and not videos:
        parse_media(config, (), images, videos, second_per_grid_ts, seconds_per_grid_ts)
        if (valid & torch.isin(ids, ids.new_tensor(config.media_ids))).any():
            raise ValueError("Media placeholders require matching grids")
        linear = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
        return linear.unsqueeze(0).expand(3, -1, -1), valid.sum(1)

    rows = [tokens[mask].tolist() for tokens, mask in zip(ids, valid, strict=True)]
    groups = parse_media(config, rows, images, videos, second_per_grid_ts, seconds_per_grid_ts)
    positions = torch.ones(3, *ids.shape, dtype=torch.long, device=ids.device)
    cursors = []
    for row, (tokens, spans) in enumerate(zip(rows, groups, strict=True)):
        pieces = []
        cursor = start = 0
        for span in spans:
            # Opening and closing delimiters use the ordinary text axis.
            length = span.start + 1 - start
            pieces.append(torch.arange(length, device=ids.device).expand(3, -1) + cursor)
            cursor += length
            t, h, w = span.grid
            height, width = h // merge, w // merge
            cell = torch.arange(t * height * width, device=ids.device)
            stride = span.seconds * vision.tokens_per_second if t > 1 else 0
            extent = max((t - 1) * stride + 1, height, width)
            if cursor + extent + len(tokens) >= 2 ** 63:
                raise ValueError("Video interval exceeds integer position range")
            temporal = cell // (height * width) * stride
            pieces.append(torch.stack((temporal, cell // width % height, cell % width)) + cursor)
            cursor += extent
            start = span.stop - 1

        tail = len(tokens) - start
        pieces.append(torch.arange(tail, device=ids.device).expand(3, -1) + cursor)
        positions[:, row, valid[row]] = torch.cat(pieces, dim=1)
        cursors.append(cursor + tail)
    return positions, torch.tensor(cursors, dtype=torch.long, device=ids.device)
