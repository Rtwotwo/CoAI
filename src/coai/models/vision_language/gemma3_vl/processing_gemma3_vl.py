"""Token-level interleaving and image crops for Gemma 3.

Sources
https://arxiv.org/abs/2503.19786
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/image_processing_gemma3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/processing_gemma3.py

This adapter works below the tokenizer. Callers supply encoded instructions
and conversation delimiters. Pan-and-scan operates on the original image
before the global view or any individual crop is resized.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .configuration_gemma3_vl import Gemma3Config


@dataclass(frozen=True)
class PanAndScan:
    """Choose crop boxes in top-to-bottom or left-to-right order.

    The first returned view is always the complete input. An elongated
    image contributes additional strips along its longer axis. The final
    strip ends at the physical boundary even for nondivisible dimensions.
    """

    min_crop_size: int = 256
    max_num_crops: int = 4
    min_ratio_to_activate: float = 1.2

    def __post_init__(self):
        if (type(self.min_crop_size) is not int or self.min_crop_size <= 0
                or type(self.max_num_crops) is not int or self.max_num_crops < 2
                or not 1 <= self.min_ratio_to_activate < math.inf):
            raise ValueError("Invalid crop size, count or activation ratio")

    def boxes(self, height: int, width: int) -> tuple[tuple[int, int, int, int], ...]:
        """Return end-exclusive top, left, bottom and right coordinates."""
        if any(type(n) is not int or n < 1 for n in (height, width)):
            raise ValueError("Expected positive image dimensions")
        whole = ((0, 0, height, width),)
        long, short = max(height, width), min(height, width)
        ratio = long / short
        if ratio < self.min_ratio_to_activate or short < self.min_crop_size:
            return whole
        count = min(math.floor(ratio + 0.5), long // self.min_crop_size)
        count = min(self.max_num_crops, max(2, count))
        span = math.ceil(long / count)
        if span < self.min_crop_size:
            return whole
        strips = []
        for start in range(0, long, span):
            end = min(long, start + span)
            if width >= height:
                strips.append((0, start, height, end))
            else:
                strips.append((start, 0, end, width))
        return whole + tuple(strips)


class Gemma3Processor:
    """Pack left-padded text, uncropped views, optional crops and answer labels.

    Each request is a sequence of text spans (lists of token IDs) and CHW
    image tensors. With images=, each question is a single text span and
    the corresponding list of images is placed before it. Empty image lists
    are legal for pure text rows. Raw bytes and unit-scaled floating pixels
    can be normalized by choosing the corresponding input_format explicitly.
    """

    def __init__(self, config: Gemma3Config):
        self.config = config

    def image_views(self, image, *, input_format="normalized", pan_and_scan=None, device=None):
        """Return a stacked tensor of square views with differentiable resizing."""
        vision = self.config.vision_config
        if (not isinstance(image, Tensor) or image.ndim != 3 or image.size(0) != vision.num_channels
                or not image.numel()):
            raise ValueError("Expected a nonempty channel-first image")
        if pan_and_scan is not None and not isinstance(pan_and_scan, PanAndScan):
            raise ValueError("Use a PanAndScan configuration or None")
        if input_format == "uint8":
            if image.dtype != torch.uint8:
                raise ValueError("Expected uint8 input")
            pixels = image.to(device=device, dtype=torch.float32) / 255
        elif input_format in ("normalized", "unit") and image.is_floating_point():
            pixels = image.to(device=device)
        else:
            raise ValueError("Choose normalized or unit floats, or uint8 bytes")
        if not torch.isfinite(pixels).all():
            raise ValueError("Images must contain finite pixels")
        if input_format == "unit" and ((pixels < 0) | (pixels > 1)).any():
            raise ValueError("Unit input must be in [0, 1]")
        h, w = pixels.shape[-2:]
        boxes = ((0, 0, h, w),) if pan_and_scan is None else pan_and_scan.boxes(h, w)
        side = vision.image_size
        views = []
        for top, left, bottom, right in boxes:
            crop = pixels[:, top:bottom, left:right]
            if crop.shape[-2:] != (side, side):
                crop = F.interpolate(crop[None].float(), (side, side), mode="bilinear",
                                     align_corners=False, antialias=True)[0].to(pixels.dtype)
            views.append(crop if input_format == "normalized" else crop * 2 - 1)
        return torch.stack(views)

    def _text(self, span):
        if isinstance(span, Tensor):
            if span.ndim != 1 or span.dtype not in (torch.int32, torch.long):
                raise ValueError("Use a one-dimensional token sequence")
            span = span.tolist()
        if not isinstance(span, (tuple, list)) or any(
            type(token) is not int or not 0 <= token < self.config.vocab_size
            or token == self.config.image_token_id for token in span
        ):
            raise ValueError("Text must contain ordinary vocabulary IDs")
        return list(span)

    def __call__(
        self, prompts, *, images=None, answers=None, input_format="normalized", pan_and_scan=None,
        before_original=(), before_crops=(), between_crops=(), device=None,
    ):
        """Expand each view into BOI, the complete patch group and EOI.

        before_original, before_crops and between_crops are optional token
        spans for a crop-aware instruction template. They are inserted only
        when the input image actually produces extra views. Supervised
        targets cover answer IDs only and include EOS if supplied by the user.
        """
        n = len(prompts)
        if n == 0 or any(x is not None and len(x) != n for x in (images, answers)):
            raise ValueError("Provide one aligned entry per request")
        cfg = self.config
        group = [cfg.boi_token_index] + [cfg.image_token_id] * cfg.mm_tokens_per_image + [cfg.eoi_token_index]
        before = self._text(before_original)
        crops = self._text(before_crops)
        separator = self._text(between_crops)
        sequences, labels, pixels = [], [], []
        for row, prompt in enumerate(prompts):
            if images is not None:
                prompt = [*images[row], self._text(prompt)]
            ids = []
            for item in prompt:
                if isinstance(item, Tensor) and item.ndim == 3:
                    views = self.image_views(item, device=device, input_format=input_format, pan_and_scan=pan_and_scan)
                    if device is None:
                        device = views.device
                    pixels.append(views)
                    if len(views) > 1:
                        ids.extend(before)
                    ids.extend(group)
                    for i in range(1, len(views)):
                        ids.extend(crops if i == 1 else separator)
                        ids.extend(group)
                else:
                    ids.extend(self._text(item))
            tail = [] if answers is None else self._text(answers[row])
            if not ids or (answers is not None and not tail):
                raise ValueError("Empty prompt or supervised answer")
            if len(ids) + len(tail) > cfg.text_config.max_position_embeddings:
                raise ValueError("Image expansion exceeds the context limit")
            sequences.append(ids + tail)
            labels.append([-100] * len(ids) + tail)
        width = max(map(len, sequences))

        def pad(rows, value):
            return torch.tensor([[value] * (width - len(row)) + row for row in rows],
                                dtype=torch.long, device=device)

        ids = pad(sequences, cfg.text_config.pad_token_id or 0)
        batch = dict(input_ids=ids, attention_mask=pad([[1] * len(row) for row in sequences], 0).bool(),
                     token_type_ids=(ids == cfg.image_token_id).long())
        if pixels:
            batch["pixel_values"] = torch.cat(pixels)
        if answers is not None:
            batch["labels"] = pad(labels, -100)
        return batch
