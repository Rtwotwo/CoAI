"""Pixtral image geometry and prompt expansion for pretokenized Mistral3 rows.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/processing_pixtral.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/image_processing_pixtral.py
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .configuration_mistral3 import Mistral3Config


def image_sizes_for(vision, image_sizes, pixels=None, *, stride=None, device=None):
    """Check real top-left rectangles separately from their shared padded canvas."""
    if isinstance(image_sizes, Tensor):
        if image_sizes.dtype not in (torch.int32, torch.long):
            raise ValueError("Expected integer image_sizes")
        image_sizes = image_sizes.tolist()
    if not isinstance(image_sizes, (tuple, list)) or not image_sizes:
        raise ValueError("Provide image_sizes as one (height, width) pair per image")
    if pixels is not None and (
        not isinstance(pixels, Tensor) or pixels.ndim != 4 or not pixels.is_floating_point()
        or pixels.shape[:2] != (len(image_sizes), vision.num_channels)
        or (device is not None and pixels.device != device)
    ):
        raise ValueError("Expected floating pixel_values [images, channels, height, width] on the model device")
    lower = stride or vision.patch_size
    sizes = []
    for size in image_sizes:
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(type(n) is not int or not lower <= n <= vision.image_size for n in size)
                or (pixels is not None and (size[0] > pixels.size(2) or size[1] > pixels.size(3)))):
            raise ValueError("Invalid image_sizes for the canvas, vision limit or patch stride")
        sizes.append(tuple(size))
    return sizes


def image_tokens(config, size):
    """Place one learned delimiter after every merged row, ending with IMG_END."""
    rows, columns = (n // config.image_stride for n in size)
    ids = ([config.image_token_id] * columns + [config.image_break_token_id]) * rows
    ids[-1] = config.image_end_token_id
    return ids


def image_spans(config, ids, valid, sizes):
    """Match whole image rectangles in batch order before scatter or prefix lookup.

    Return compact token offsets and flat image indices. A total patch count
    alone cannot detect misplaced breaks, swapped grids or split batch rows.
    """
    media = torch.isin(ids, ids.new_tensor(config.media_ids))
    if (media & ~valid).any():
        raise ValueError("Image tokens and delimiters cannot be masked")
    result = [[] for _ in range(len(ids))]
    index = 0
    for row in media.any(1).nonzero(as_tuple=True)[0].tolist():
        tokens = ids[row, valid[row]].tolist()
        offset = 0
        while offset < len(tokens):
            if tokens[offset] not in config.media_ids:
                offset += 1
                continue
            if index >= len(sizes):
                raise ValueError("Image tokens require matching image data")
            block = image_tokens(config, sizes[index])
            stop = offset + len(block)
            if tokens[offset:stop] != block:
                raise ValueError("Image tokens, row breaks or end do not match image_sizes in this row")
            result[row].append((offset, stop, index))
            index += 1
            offset = stop
    if index != len(sizes):
        raise ValueError("Images without matching image tokens")
    return result


def pack_images(images):
    """Keep actual pixel sizes while padding only the bottom and right for convolution."""
    sizes = [tuple(image.shape[-2:]) for image in images]
    height, width = map(max, zip(*sizes))
    pixels = torch.stack([F.pad(x, (0, width - w, 0, height - h)) for x, (h, w) in zip(images, sizes)])
    return dict(pixel_values=pixels, image_sizes=torch.tensor(sizes, device=pixels.device))


class Mistral3Processor:
    """Interleave ordinary ID sequences and CHW images, then pad the text batch."""

    def __init__(self, config: Mistral3Config, *, padding_side="left"):
        if padding_side not in ("left", "right"):
            raise ValueError("Choose left or right padding")
        self.config = config
        self.padding_side = padding_side

    def _image(self, image):
        vision = self.config.vision_config
        stride = self.config.image_stride
        if image.ndim != 3 or not image.numel() or image.size(0) != vision.num_channels:
            raise ValueError("Expected a nonempty CHW image")
        h, w = image.shape[-2:]
        if image.is_floating_point():
            if max(h, w) > vision.image_size or h % stride or w % stride or not torch.isfinite(image).all():
                raise ValueError("Normalized images must be finite, within image_size and aligned to image_stride")
            return image
        if image.dtype != torch.uint8 or image.size(0) != 3:
            raise ValueError("Use normalized floating images or uint8 RGB")
        # Match the slow 4.57.3 image processor's PIL bicubic resize and CLIP statistics.
        import numpy as np
        from PIL import Image

        ratio = max(1., max(h, w) / vision.image_size)
        height, width = (math.ceil(math.floor(n / ratio) / stride) * stride for n in (h, w))
        if min(height, width) == 0 or max(height, width) > vision.image_size:
            raise ValueError("The resized image cannot fit the configured patch grid")
        source = Image.fromarray(image.permute(1, 2, 0).cpu().numpy())
        resized = source.resize((width, height), Image.Resampling.BICUBIC)
        rgb = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255.
        mean = rgb.new_tensor([0.48145466, 0.4578275, 0.40821073])
        std = rgb.new_tensor([0.26862954, 0.26130258, 0.27577711])
        return ((rgb - mean[:, None, None]) / std[:, None, None]).to(image.device)

    def _text(self, part):
        if isinstance(part, Tensor):
            part = part.tolist()
        if not isinstance(part, (list, tuple)) or any(
            type(t) is not int or not 0 <= t < self.config.vocab_size or t in self.config.media_ids for t in part
        ):
            raise ValueError("Expected ordinary text token IDs without image control tokens")
        return list(part)

    def __call__(self, rows, *, answers=None, device=None):
        """Return processor tensors with optional unshifted, answer-only labels."""
        if not rows or (answers is not None and len(answers) != len(rows)):
            raise ValueError("Provide a nonempty batch and one optional answer per row")
        tokens, labels, images = [], [], []
        for i, row in enumerate(rows):
            ids = []
            for part in row:
                if isinstance(part, Tensor) and part.ndim != 1:
                    image = self._image(part).to(device=device)
                    images.append(image)
                    ids.extend(image_tokens(self.config, image.shape[-2:]))
                else:
                    ids.extend(self._text(part))
            answer = self._text(answers[i]) if answers is not None else []
            if not ids or (answers is not None and not answer):
                raise ValueError("Expected nonempty prompts and supervised answers")
            tokens.append(ids + answer)
            labels.append([-100] * len(ids) + answer)
        width = max(map(len, tokens))
        pad = self.config.pad_token_id
        if pad is None and any(len(t) != width for t in tokens):
            raise ValueError("Batching different lengths requires pad_token_id")
        if device is None and images:
            device = images[0].device

        def padded(data, fill, dtype):
            result = []
            for seq in data:
                extra = [fill] * (width - len(seq))
                result.append(extra + seq if self.padding_side == "left" else seq + extra)
            return torch.tensor(result, dtype=dtype, device=device)

        batch = dict(input_ids=padded(tokens, pad, torch.long),
                     attention_mask=padded([[True] * len(t) for t in tokens], False, torch.bool))
        if images:
            batch.update(pack_images(images))
        if answers is not None:
            batch["labels"] = padded(labels, -100, torch.long)
        return batch
