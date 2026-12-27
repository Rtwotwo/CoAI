"""Llama 4 aspect-ratio tiling and interleaved image prompts.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/image_processing_llama4_fast.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/processing_llama4.py
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _resize(image, height, width):
    """Bilinearly resample CHW pixels while preserving the input dtype."""
    if image.shape[-2:] == (height, width):
        return image
    raw = image.dtype == torch.uint8
    native = raw and image.device.type == "cpu" and "AVX2" in torch.backends.cpu.get_cpu_capability()
    source = image if native or image.dtype == torch.float64 else image.float()
    resized = F.interpolate(source[None], (height, width), mode="bilinear", align_corners=False, antialias=True)[0]
    if raw and not native:
        resized = resized.round()
    return resized.to(image.dtype)


class Llama4Processor:
    """Pack token sequences, optional strings and CHW images in encounter order.

    A grid of one uses a single aspect-preserving tile. Larger grids append a
    square overview after all detail tiles. Text and answers exclude media IDs.
    """

    def __init__(self, config, tokenizer=None, *, max_patches: int = 16):
        if type(max_patches) is not int or max_patches < 1:
            raise ValueError("max_patches must be a positive integer")
        self.config = config
        self.tokenizer = tokenizer
        self._grids = tuple((r, c) for r in range(1, max_patches + 1)
                            for c in range(1, max_patches // r + 1))

    def tile_grid(self, height: int, width: int) -> tuple[int, int]:
        """Plan (rows, columns) without pixels. Add one overview only for a multi-tile grid."""
        if any(type(n) is not int or n < 1 for n in (height, width)):
            raise ValueError("Image height and width must be positive integers")
        side = self.config.vision_config.image_size

        def rank(grid):
            rows, cols = grid
            scale = min(side * rows / height, side * cols / width)
            # Prefer the smallest sufficient enlargement, otherwise lose as
            # little resolution as possible. Break scale ties by canvas area.
            return (scale < 1, scale if scale >= 1 else -scale, rows * cols)

        return min(self._grids, key=rank)

    def _views(self, image):
        vision = self.config.vision_config
        if image.ndim != 3 or not image.numel() or image.size(0) != vision.num_channels:
            raise ValueError("Expected one nonempty CHW image with the configured channel count")
        raw = image.dtype == torch.uint8 and image.size(0) == 3
        if not raw and not (image.is_floating_point() and image.isfinite().all()):
            raise ValueError("Supply uint8 RGB or finite normalized floating-point pixels")
        _, height, width = image.shape
        rows, cols = self.tile_grid(height, width)
        side = vision.image_size
        # Cap enlargement at a single tile per axis before fitting the aspect ratio.
        h = min(rows * side, max(side, height))
        w = min(cols * side, max(side, width))
        if w / width < h / height:
            h = max(1, math.floor(height * (w / width)))
        else:
            w = max(1, math.floor(width * (h / height)))
        detail = _resize(image, h, w)
        canvas = F.pad(detail, (0, cols * side - w, 0, rows * side - h), value=0 if raw else -1)
        tiles = canvas.unfold(1, side, side).unfold(2, side, side).permute(1, 2, 0, 3, 4).flatten(0, 1)
        if rows * cols > 1:
            overview = _resize(image, side, side)
            tiles = torch.cat((tiles, overview[None]))
        if raw:
            # The original processor rounds the rescaled RGB values to bfloat16.
            tiles = (tiles.bfloat16() * (1.0 / 255) - 0.5) / 0.5
        return tiles, (rows, cols)

    def preprocess(self, image: Tensor) -> Tensor:
        """Return [tiles, channels, side, side] for one RGB or normalized image."""
        return self._views(image)[0]

    def _image_ids(self, rows, cols):
        cfg = self.config
        slots = [cfg.image_token_id] * cfg.vision_config.tokens_per_tile
        ids = [cfg.boi_token_index]
        if rows * cols > 1:
            for _ in range(rows):
                for column in range(cols):
                    ids.extend(slots)
                    ids.append(cfg.tile_x_separator_id if column + 1 < cols else cfg.tile_y_separator_id)
        ids.append(cfg.image_separator_id)
        ids.extend(slots)
        ids.append(cfg.eoi_token_index)
        return ids

    def _text(self, part):
        if isinstance(part, str):
            if self.tokenizer is None:
                raise ValueError("String segments require a tokenizer")
            encoded = self.tokenizer.encode(part, add_special_tokens=False)
            part = getattr(encoded, "ids", encoded)
        if isinstance(part, Tensor):
            part = part.tolist()
        ids = [part] if isinstance(part, int) else list(part)
        cfg = self.config
        if any(type(i) is not int or not 0 <= i < cfg.vocab_size or i in cfg.media_ids for i in ids):
            raise ValueError("Text IDs must be in vocabulary and exclude reserved media IDs")
        return ids

    def __call__(self, rows, *, answers=None, device=None, padding_side="left"):
        """Pad prompts on either side and supervise only the supplied answer suffixes."""
        if not rows or answers is not None and len(rows) != len(answers):
            raise ValueError("Provide a nonempty batch and one answer per row when supervising")
        if padding_side not in ("left", "right"):
            raise ValueError("Choose left or right padding")

        sequences, targets, images = [], [], []
        for index, row in enumerate(rows):
            prompt = []
            for part in row:
                if isinstance(part, Tensor) and part.ndim > 1:
                    tiles, grid = self._views(part)
                    images.append(tiles)
                    prompt.extend(self._image_ids(*grid))
                else:
                    prompt.extend(self._text(part))
            answer = [] if answers is None else self._text(answers[index])
            if not prompt or answers is not None and not answer:
                raise ValueError("Prompts and supervised answers must be nonempty")
            sequences.append(prompt + answer)
            if answers is not None:
                targets.append([-100] * len(prompt) + answer)

        width = max(map(len, sequences))
        pad = self.config.pad_token_id
        if pad is None and any(len(seq) != width for seq in sequences):
            raise ValueError("Batching ragged prompts requires pad_token_id")

        def padded(values, fill):
            batch = []
            for seq in values:
                extra = [fill] * (width - len(seq))
                batch.append(extra + seq if padding_side == "left" else seq + extra)
            return torch.tensor(batch, device=device)

        output = dict(input_ids=padded(sequences, pad),
                      attention_mask=padded([[True] * len(seq) for seq in sequences], False))
        if images:
            output["pixel_values"] = torch.cat([tiles.to(output["input_ids"].device) for tiles in images])
        if answers is not None:
            output["labels"] = padded(targets, -100)
        return output
