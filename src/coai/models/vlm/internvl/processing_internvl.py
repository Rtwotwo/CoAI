"""Dynamic RGB tiling and interleaved InternVL prompts.

https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/train/dataset.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/got_ocr2/image_processing_got_ocr2.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/processing_internvl.py
https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/preprocessor_config.json
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from .configuration_internvl import InternVLConfig


def _resizer(image: Tensor):
    """Resize the canvas and thumbnail independently from the same RGB source."""
    def torch_resize(height, width):
        return F.interpolate(image[None], size=(height, width), mode="bicubic",
                             align_corners=False, antialias=True)

    if image.dtype != torch.uint8 or image.device.type != "cpu":
        return torch_resize
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return torch_resize

    # HF uses Pillow's bicubic filter. Its pass order affects intermediate uint8 rounding.
    # https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/image_transforms.py
    source = Image.fromarray(image.permute(1, 2, 0).contiguous().numpy())

    def pillow_resize(height, width):
        resized = source.resize((width, height), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(resized)).permute(2, 0, 1).contiguous()[None]

    return pillow_resize


class InternVLProcessor:
    """Pack ID sequences and CHW tensors, optionally encoding strings with a local tokenizer."""

    def __init__(self, config: InternVLConfig, tokenizer=None, *, min_patches=1, max_patches=12,
                 use_thumbnail=True, start_image_token_id=None, end_image_token_id=None):
        if type(min_patches) is not int or type(max_patches) is not int or not 1 <= min_patches <= max_patches:
            raise ValueError("Expected 1 <= min_patches <= max_patches")
        if config.vision_config.num_channels != 3:
            raise ValueError("InternVLProcessor requires RGB tiles")
        self.config = config
        self.tokenizer = tokenizer
        self.side = config.vision_config.image_size[0]
        self.use_thumbnail = use_thumbnail
        # For equal areas HF visits narrower grids first.
        self.grids = [(cols, area // cols) for area in range(min_patches, max_patches + 1)
                      for cols in range(1, area + 1) if area % cols == 0]
        marker = config.image_token_id
        if getattr(tokenizer, "context_image_token_id", marker) != marker:
            raise ValueError("Tokenizer and model disagree on the image token")
        if start_image_token_id is None and end_image_token_id is None:
            # The tiny vocabulary follows the consecutive <img>, </img>,
            # <IMG_CONTEXT> ordering in the published 1B tokenizer.
            start_image_token_id = getattr(tokenizer, "start_image_token_id", marker - 2)
            end_image_token_id = getattr(tokenizer, "end_image_token_id", marker - 1)
        self.start_image_token_id = start_image_token_id
        self.end_image_token_id = end_image_token_id
        self.controls = (start_image_token_id, end_image_token_id, marker)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            self.pad_token_id = config.pad_token_id
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or self.pad_token_id not in range(config.vocab_size)
        ):
            raise ValueError("Tokenizer pad_token_id outside the model vocabulary")
        eos = config.text_config.eos_token_id
        text_controls = [self.pad_token_id, config.text_config.bos_token_id, *(eos if isinstance(eos, list) else [eos])]
        if (any(type(t) is not int or t not in range(config.vocab_size) for t in self.controls)
                or len(set(self.controls)) != 3 or set(self.controls).intersection(text_controls)):
            raise ValueError("Supply distinct in-vocabulary image controls separate from text controls")

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """Return columns and rows, preferring larger tied grids above half their canvas area."""
        if height <= 0 or width <= 0:
            raise ValueError("Images must have positive dimensions")
        ratio = width / height
        best, error = self.grids[0], float("inf")
        for cols, rows in self.grids:
            delta = abs(cols / rows - ratio)
            if delta < error or (delta == error and 2 * height * width > self.side ** 2 * cols * rows):
                best, error = (cols, rows), delta
        return best

    def tiles(self, image: Tensor) -> Tensor:
        """Return normalized row-major tiles and, for split images, a final global thumbnail."""
        if (not isinstance(image, Tensor) or image.ndim != 3 or image.size(0) != 3 or not image.numel()
                or (image.dtype != torch.uint8 and not image.is_floating_point())):
            raise ValueError("Expected a nonempty RGB CHW uint8 or floating tensor")
        if image.is_floating_point():
            if not ((image >= 0) & (image <= 1)).all():
                raise ValueError("Floating RGB values must lie in [0, 1]")
            image = image.float()
        cols, rows = self.grid(*image.shape[1:])
        side = self.side

        resize = _resizer(image)
        canvas = resize(rows * side, cols * side)
        tiles = canvas.view(3, rows, side, cols, side).permute(1, 3, 0, 2, 4).flatten(0, 1)
        if self.use_thumbnail and len(tiles) > 1:
            tiles = torch.cat((tiles, resize(side, side)))
        pixels = tiles.float() / 255 if tiles.dtype == torch.uint8 else tiles.clamp(0, 1)
        mean = pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return (pixels - mean) / std

    def _text(self, part):
        if isinstance(part, str):
            if self.tokenizer is None:
                raise ValueError("Pass a tokenizer to encode strings")
            part = self.tokenizer.encode(part, add_special_tokens=False)
        if isinstance(part, Tensor) and part.ndim == 1:
            part = part.tolist()
        if not isinstance(part, (list, tuple)) or any(
            type(t) is not int or t not in range(self.config.vocab_size) or t in self.controls for t in part
        ):
            raise ValueError("Text must be a sequence of ordinary vocabulary IDs")
        return list(part)

    def __call__(self, rows, *, answers=None, device=None):
        """Left-pad each prompt and supervise only its optional answer suffix."""
        if not rows or (answers is not None and len(answers) != len(rows)):
            raise ValueError("Provide a batch with one optional answer per row")
        sequences, labels, images = [], [], []
        for index, row in enumerate(rows):
            ids = []
            for part in row:
                if isinstance(part, Tensor) and part.ndim != 1:
                    tiles = self.tiles(part)
                    images.append(tiles)
                    ids.append(self.start_image_token_id)
                    ids.extend([self.config.image_token_id] * (len(tiles) * self.config.image_seq_length))
                    ids.append(self.end_image_token_id)
                else:
                    ids.extend(self._text(part))
            answer = [] if answers is None else self._text(answers[index])
            if not ids or (answers is not None and not answer):
                raise ValueError("Expected nonempty prompt and answer sequences")
            sequences.append(ids + answer)
            if answers is not None:
                labels.append([-100] * len(ids) + answer)
        lengths = list(map(len, sequences))
        width = max(lengths)
        if min(lengths) < width and self.pad_token_id is None:
            raise ValueError("Set pad_token_id for variable-length batches")

        def padded(data, pad):
            return torch.tensor([[pad] * (width - len(row)) + row for row in data], dtype=torch.long, device=device)

        batch = {"input_ids": padded(sequences, self.pad_token_id)}
        lengths = torch.tensor(lengths, device=device)
        batch["attention_mask"] = torch.arange(width, device=device) >= width - lengths[:, None]
        if images:
            batch["pixel_values"] = torch.cat(images).to(batch["input_ids"].device)
        if answers is not None:
            batch["labels"] = padded(labels, -100)
        return batch
