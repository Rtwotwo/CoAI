"""Contiguous multimodal rotary bands and absolute video time for Qwen2.5-VL.

https://arxiv.org/abs/2502.13923
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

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


def positions_and_cursor(
    config: Qwen2_5_VLConfig, ids: Tensor, valid: Tensor, image_grid_thw=None,
    video_grid_thw=None, second_per_grid_ts=None, seconds_per_grid_ts=None,
) -> tuple[Tensor, Tensor]:
    """Check complete spans and advance each row by its largest occupied axis."""
    if not valid.any(dim=1).all():
        raise ValueError("Each prompt must have at least one visible token")
    if seconds_per_grid_ts is not None:
        if second_per_grid_ts is not None:
            raise ValueError("Supply only one video timing argument")
        second_per_grid_ts = seconds_per_grid_ts
    vision = config.vision_config
    merge = vision.spatial_merge_size
    images = read_grid(image_grid_thw, merge, image=True)
    videos = read_grid(video_grid_thw, merge, image=False)
    intervals = _intervals(second_per_grid_ts, len(videos))
    if not images and not videos:
        if (valid & torch.isin(ids, ids.new_tensor(config.media_ids))).any():
            raise ValueError("Media placeholders require matching grids")
        linear = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
        return linear.unsqueeze(0).expand(3, -1, -1), valid.sum(1)

    # Grids are packed across rows separately for each modality. Start and
    # end markers occupy ordinary language positions outside each rectangle.
    queues = {
        config.image_token_id: iter(zip(images, [0] * len(images))),
        config.video_token_id: iter(zip(videos, intervals)),
    }
    positions = torch.ones(3, *ids.shape, dtype=torch.long, device=ids.device)
    cursors = []
    for row, (tokens, mask) in enumerate(zip(ids, valid)):
        sequence = tokens[mask].tolist()
        pieces = []
        cursor = start = i = 0
        while i < len(sequence):
            token = sequence[i]
            if token not in config.media_ids:
                i += 1
                continue
            if token != config.vision_start_token_id or i + 1 == len(sequence):
                raise ValueError("Expected a wrapped media placeholder span")
            symbol = sequence[i + 1]
            item = next(queues[symbol], None) if symbol in queues else None
            if item is None:
                raise ValueError("Media order or count disagrees with the supplied grids")
            (t, h, w), interval = item
            rows, cols = h // merge, w // merge
            count = t * rows * cols
            end = i + 1 + count
            if (end >= len(sequence) or sequence[end] != config.vision_end_token_id
                    or sequence[i + 1:end] != [symbol] * count):
                raise ValueError("Invalid media placeholder span for the given grid")
            length = i + 1 - start
            pieces.append(torch.arange(length, device=ids.device).expand(3, -1) + cursor)
            cursor += length
            cell = torch.arange(count, device=ids.device)
            stride = interval * vision.tokens_per_second
            temporal = cell // (rows * cols) * stride
            pieces.append(torch.stack((temporal, cell // cols % rows, cell % cols)) + cursor)
            cursor += max((t - 1) * stride + 1, rows, cols)
            start, i = end, end + 1

        tail = len(sequence) - start
        pieces.append(torch.arange(tail, device=ids.device).expand(3, -1) + cursor)
        positions[:, row, mask] = torch.cat(pieces, dim=1)
        cursors.append(cursor + tail)
    if any(next(queue, None) is not None for queue in queues.values()):
        raise ValueError("Unused media grids remain after matching prompt rows")
    return positions, torch.tensor(cursors, dtype=torch.long, device=ids.device)
