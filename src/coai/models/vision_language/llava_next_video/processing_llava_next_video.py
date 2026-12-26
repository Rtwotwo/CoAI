"""Prepare AnyRes stills and single-view video frames for LLaVA-NeXT-Video.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/preprocessor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/processing_llava_next_video.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/video_processing_utils.py
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ..llava_next import LlavaNextProcessor
from ..llava_next.processing_llava_next import _MEAN, _STD
from .configuration_llava_next_video import LlavaNextVideoConfig


@dataclass(frozen=True)
class _VideoSpan:
    """Reserve markers for a prepared clip while the AnyRes processor packs a row."""

    frames: int


class LlavaNextVideoProcessor(LlavaNextProcessor):
    """Pack text, CHW stills and decoded TCHW clips in any order.

    Text segments can be IDs or strings with a caller-supplied tokenizer.
    Include desired chat delimiters and special text tokens explicitly. Each
    TCHW tensor is one clip, including when it contains only a single frame.
    """

    def __init__(self, config: LlavaNextVideoConfig, tokenizer=None):
        """Use the same optional tokenizer and AnyRes image path as LLaVA-NeXT."""
        super().__init__(config, tokenizer)

    def _text(self, value):
        """Expand internal clip spans while rejecting user-supplied media IDs."""
        if isinstance(value, _VideoSpan):
            return [self.config.video_token_id] * (value.frames * self.config.video_tokens_per_frame)
        ids = super()._text(value)
        if self.config.video_token_id in ids:
            raise ValueError("Supply a TCHW clip for video markers")
        return ids

    def preprocess_video(self, frames: Tensor) -> Tensor:
        """Resize the short side and center-crop each frame to the CLIP square.

        Pass uint8 RGB for rescaling and CLIP normalization. Floating-point
        tensors already use normalized coordinates and retain their gradients.
        Frame sampling and ordering belong to the caller.
        """
        vision = self.config.vision_config
        if (not isinstance(frames, Tensor) or frames.ndim != 4 or not frames.numel()
                or frames.size(1) != vision.num_channels):
            raise ValueError("Expected a nonempty TCHW video with the configured channels")
        raw = frames.dtype == torch.uint8
        if raw and frames.size(1) != 3:
            raise ValueError("Raw video frames must be uint8 RGB")
        if not raw and (not frames.is_floating_point() or not frames.isfinite().all()):
            raise ValueError("Supply uint8 RGB or finite normalized floating-point frames")
        h, w = frames.shape[-2:]
        side = vision.image_size
        size = (side * h // min(h, w), side * w // min(h, w))
        if size != (h, w):
            source = frames if raw and frames.device.type == "cpu" else frames.float()
            resized = F.interpolate(source, size, mode="bicubic", align_corners=False, antialias=True)
            if raw and resized.dtype != torch.uint8:
                resized = resized.round().clamp(0, 255)
            frames = resized.to(frames.dtype)
        top, left = (size[0] - side) // 2, (size[1] - side) // 2
        crop = frames[:, :, top:top + side, left:left + side]
        if not raw:
            return crop
        pixels = crop.float() / 255.0
        mean, std = (pixels.new_tensor(values)[None, :, None, None] for values in (_MEAN, _STD))
        return (pixels - mean) / std

    def __call__(self, rows, *, answers=None, device=None, padding_side="left"):
        """Expand each visual occurrence and supervise only optional answer suffixes.

        Video pixels have shape [clips, max_frames, channels, side, side].
        Unequal clip lengths add an integer video_frame_counts vector. Temporal
        padding occupies no text slots and never enters the vision encoder.
        """
        clips, prompts = [], []
        for row in rows:
            parts = []
            for part in row:
                if isinstance(part, Tensor) and part.ndim == 4:
                    clips.append(self.preprocess_video(part))
                    part = _VideoSpan(len(part))
                parts.append(part)
            prompts.append(parts)
        batch = super().__call__(prompts, answers=answers, device=device, padding_side=padding_side)
        if clips:
            target = batch["input_ids"].device
            counts = [len(clip) for clip in clips]
            batch["pixel_values_videos"] = torch.nn.utils.rnn.pad_sequence(
                [clip.to(target) for clip in clips], batch_first=True,
            )
            if min(counts) != max(counts):
                batch["video_frame_counts"] = torch.tensor(counts, device=target)
        return batch
