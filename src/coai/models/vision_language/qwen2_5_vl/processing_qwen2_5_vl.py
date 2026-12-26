"""Pack normalized images, video clips and tokenized text for Qwen2.5-VL.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..qwen3_vl.processing_qwen3_vl import patchify
from .configuration_qwen2_5_vl import Qwen2_5_VLConfig


@dataclass(frozen=True)
class Video:
    """Normalized TCHW frames with the interval between temporal patch groups."""

    frames: Tensor
    seconds_per_grid_ts: float = 1.0


class Qwen2_5_VLProcessor:
    """Construct a left-padded batch with one wrapped span per image or whole clip."""

    def __init__(self, config: Qwen2_5_VLConfig):
        self.config = config

    def _text(self, segment):
        tokens = list(segment)
        if any(type(t) is not int or t not in range(self.config.vocab_size) or t in self.config.media_ids
               for t in tokens):
            raise ValueError("Text must contain ordinary vocabulary IDs")
        return tokens

    def __call__(self, rows, *, answers=None, device=None) -> dict[str, Tensor]:
        if not rows or (answers is not None and len(rows) != len(answers)):
            raise ValueError("Expected prompts with one optional answer per row")
        cfg = self.config
        sequences, targets, images, videos, seconds = [], [], [], [], []
        for index, parts in enumerate(rows):
            tokens = []
            for segment in parts:
                if isinstance(segment, Video):
                    frames, interval = segment.frames, segment.seconds_per_grid_ts
                    if frames.ndim != 4 or not 0 <= interval < math.inf:
                        raise ValueError("Expected a TCHW clip and a finite nonnegative interval")
                    seconds.append(interval)
                    items, symbol = videos, cfg.video_token_id
                elif isinstance(segment, Tensor):
                    if segment.ndim != 3:
                        raise ValueError("Provide a CHW image or wrap TCHW frames in Video")
                    frames, items, symbol = segment, images, cfg.image_token_id
                else:
                    tokens.extend(self._text(segment))
                    continue
                patches, grid = patchify(frames, cfg.vision_config)
                if device is None:
                    device = patches.device
                items.append((patches.to(device), grid))
                tokens.append(cfg.vision_start_token_id)
                tokens.extend([symbol] * (len(patches) // cfg.vision_config.spatial_merge_size ** 2))
                tokens.append(cfg.vision_end_token_id)
            if not tokens:
                raise ValueError("Empty prompt row")
            if answers is not None:
                answer = self._text(answers[index])
                if not answer:
                    raise ValueError("Expected a nonempty answer")
                targets.append(answer)
                tokens.extend(answer)
            sequences.append(tokens)

        width = max(map(len, sequences))

        def batch(rows, pad):
            return torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device, dtype=torch.long)

        result = {"input_ids": batch(sequences, cfg.text_config.pad_token_id or 0)}
        lengths = torch.tensor(list(map(len, sequences)), device=device)
        result["attention_mask"] = torch.arange(width, device=device) >= width - lengths[:, None]
        if targets:
            result["labels"] = batch(targets, -100)
        for items, name, key in ((images, "image", "pixel_values"), (videos, "video", "pixel_values_videos")):
            if items:
                patches, grids = zip(*items)
                result[key] = torch.cat(patches)
                result[f"{name}_grid_thw"] = torch.tensor(grids, device=device)
        if videos:
            result["second_per_grid_ts"] = torch.tensor(seconds, device=device, dtype=torch.float32)
        return result
