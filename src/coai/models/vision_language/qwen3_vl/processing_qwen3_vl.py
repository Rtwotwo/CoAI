"""Pack already normalized image and video tensors into Qwen3-VL prompt batches.

Ordering and temporal padding follow the Qwen image processor and Qwen3-VL
timestamp convention. The caller owns resizing, frame sampling, normalization
and text tokenization. No network access or tokenizer dependency is involved.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig


@dataclass(frozen=True)
class Video:
    """A normalized [frames, channels, height, width] clip in chronological order.

    Supply one sequence of tokenized timestamp labels per temporal patch.
    Empty stamps allow experiments without time annotations.
    """

    frames: Tensor
    timestamps: Sequence[Sequence[int]] | None = None


def patchify(frames: Tensor, config: Qwen3VLVisionConfig) -> tuple[Tensor, tuple[int, int, int]]:
    """Group neighbors in merge-cell order before flattening each C,T,H,W patch.

    Images receive a singleton time axis. Replication of the final frame
    fills an incomplete temporal group without mixing different examples.
    Spatial dimensions must already be multiples of the merge-cell size.
    """
    if frames.ndim == 3:
        frames = frames.unsqueeze(0)
    if frames.ndim != 4 or not frames.numel() or not frames.is_floating_point():
        raise ValueError("Expected nonempty normalized floating image or video tensors")
    time, channels, height, width = frames.shape
    p, t, m = config.patch_size, config.temporal_patch_size, config.spatial_merge_size
    if channels != config.in_channels or height % (p * m) or width % (p * m):
        raise ValueError("Image channels and spatial dimensions must fit complete merge cells")
    if time % t:
        frames = torch.cat((frames, frames[-1:].expand(t - time % t, -1, -1, -1)))
    grid = (frames.size(0) // t, height // p, width // p)
    blocks = frames.reshape(grid[0], t, channels, grid[1] // m, m, p, grid[2] // m, m, p)
    ordered = blocks.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return ordered.reshape(-1, config.patch_width), grid


class Qwen3VLProcessor:
    """Build a left-padded prompt batch from interleaved media and integer IDs.

    Each row is an ordered sequence of text segments, CHW image tensors and
    Video objects. Media are flattened in row-major order within each type.
    Optional answers create labels only for the supplied answer tokens.
    """

    def __init__(self, config: Qwen3VLConfig):
        self.config = config

    def _tokens(self, segment: Sequence[int]) -> list[int]:
        values = list(segment)
        if any(type(i) is not int or not 0 <= i < self.config.vocab_size or i in self.config.media_ids
               for i in values):
            raise ValueError("Text segments require non-media vocabulary IDs")
        return values

    def __call__(
        self, rows: Sequence[Sequence[Sequence[int] | Tensor | Video]], *,
        answers: Sequence[Sequence[int]] | None = None, device=None,
    ) -> dict[str, Tensor]:
        """Return keyword arguments for forward, loss or generation on one device."""
        if not rows or (answers is not None and len(rows) != len(answers)):
            raise ValueError("Provide nonempty rows with one optional answer each")
        cfg = self.config
        sequences, labels = [], []
        pixels = {"image": [], "video": []}
        grids = {"image": [], "video": []}
        for row_index, parts in enumerate(rows):
            ids = []
            for part in parts:
                if not isinstance(part, (Tensor, Video)):
                    ids.extend(self._tokens(part))
                    continue
                is_video = isinstance(part, Video)
                media = part.frames if is_video else part
                if media.ndim != (4 if is_video else 3):
                    raise ValueError("Use CHW images or Video objects containing TCHW frames")
                kind = "video" if is_video else "image"
                symbol = cfg.video_token_id if is_video else cfg.image_token_id
                patches, grid = patchify(media, cfg.vision_config)
                if device is None:
                    device = patches.device
                pixels[kind].append(patches.to(device))
                grids[kind].append(grid)
                stamps = part.timestamps if is_video else None
                if stamps is not None and len(stamps) != grid[0]:
                    raise ValueError("Supply one timestamp per temporal patch")
                size = grid[1] * grid[2] // cfg.vision_config.spatial_merge_size ** 2
                for index in range(grid[0]):
                    if stamps is not None:
                        ids.extend(self._tokens(stamps[index]))
                    ids.append(cfg.vision_start_token_id)
                    ids.extend([symbol] * size)
                    ids.append(cfg.vision_end_token_id)
            if not ids:
                raise ValueError("An empty prompt cannot predict a first token")
            if answers is not None:
                answer = self._tokens(answers[row_index])
                if not answer:
                    raise ValueError("Supervised answers must be nonempty")
                labels.append([-100] * len(ids) + answer)
                ids.extend(answer)
            sequences.append(ids)

        width = max(map(len, sequences))
        pad = cfg.text_config.pad_token_id or 0
        def left_pad(items, fill):
            return torch.tensor([[fill] * (width - len(row)) + row for row in items],
                                dtype=torch.long, device=device)

        inputs = dict(
            input_ids=left_pad(sequences, pad),
            attention_mask=left_pad([[1] * len(row) for row in sequences], 0).bool(),
        )
        if labels:
            inputs["labels"] = left_pad(labels, -100)
        for kind, name in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if pixels[kind]:
                inputs[name] = torch.cat(pixels[kind])
                inputs[f"{kind}_grid_thw"] = torch.tensor(grids[kind], dtype=torch.long, device=device)
        return inputs
