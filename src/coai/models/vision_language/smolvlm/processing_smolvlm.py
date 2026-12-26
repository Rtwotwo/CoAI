"""Pack sampled video frames and images using SmolVLM's shared image token.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/preprocessor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/processing_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/video_processing_smolvlm.py
"""

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from ..idefics3.processing_idefics3 import Idefics3Processor


class SmolVLMProcessor(Idefics3Processor):
    """Interleave token sequences, CHW images and ordered TCHW frame stacks.

    A standalone uint8 image follows the released tiling recipe. Stacks
    contain one view per frame, even for uint8 RGB. Float tensors are
    already normalized. Provide a tokenizer for strings and image tags.
    """

    @staticmethod
    def _resize_rgb(stack, size):
        """Antialias and round to byte precision between fast tensor resizes."""
        if stack.shape[-2:] == size:
            return stack
        source = stack if stack.device.type == "cpu" else stack.float()
        result = F.interpolate(source, size, mode="bicubic", align_corners=False, antialias=True)
        return result if result.dtype == torch.uint8 else result.round_().clamp_(0, 255).byte()

    def _resize_longest_edge(self, stack):
        height, width = stack.shape[-2:]
        edge = self.longest_edge
        ratio = width / height
        short = int(edge / ratio) if ratio >= 1 else int(edge * ratio)
        short = max(1, short + short % 2)
        return self._resize_rgb(stack, (short, edge) if ratio >= 1 else (edge, short))

    def _frames(self, stack):
        if (not isinstance(stack, Tensor) or stack.ndim != 4 or not stack.numel()
                or stack.size(1) != self.config.vision_config.num_channels):
            raise ValueError("Expected a nonempty frame stack [frames, channels, height, width]")
        if stack.dtype != torch.uint8:
            return stack
        if stack.size(1) != 3:
            raise ValueError("Raw video frames must be uint8 RGB")

        # Keep the released canvas size, including the unused 384/14 border.
        # Chunk before the four-canvas resize to bound temporary memory.
        frames = torch.cat([
            self._resize_rgb(self._resize_longest_edge(chunk), (self.side, self.side))
            for chunk in stack.split(4)
        ])
        return (frames.float() / 255. - 0.5) / 0.5

    def video(self, frames: Tensor, *, timestamps) -> list:
        """Return row parts with the reference frame labels, in seconds.

        Insert with *processor.video(frames, timestamps=seconds). The caller
        supplies the surrounding video introduction and chat delimiters.
        """
        frames = self._frames(frames)
        if len(timestamps) != len(frames):
            raise ValueError("Provide one timestamp per sampled frame")
        parts = []
        previous = 0.
        for frame, seconds in zip(frames, timestamps, strict=True):
            seconds = float(seconds)
            if not math.isfinite(seconds) or seconds < previous:
                raise ValueError("Expected finite, nonnegative, ordered timestamps")
            minutes, second = divmod(int(seconds), 60)
            parts.extend((f"\nFrame from {minutes:02d}:{second:02d}:", frame))
            previous = seconds
        return parts

    def _parts(self, row):
        for part in row:
            if isinstance(part, Tensor) and part.ndim == 4:
                yield from self._frames(part)
            else:
                yield part

    def __call__(self, rows, *, answers=None, device=None):
        """Expand each stack in place before left padding and answer masking."""
        return super().__call__([self._parts(row) for row in rows], answers=answers, device=device)
