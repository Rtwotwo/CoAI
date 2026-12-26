"""Pack variable-resolution CLIP views and matching LLaVA-NeXT marker spans.

https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/preprocessor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/image_processing_llava_next.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/processing_llava_next.py
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from ..llava import LlavaProcessor
from .anyres import image_layout
from .configuration_llava_next import LlavaNextConfig


_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)


def _rgb_views(image, side, resized):
    """Use Pillow's reference bicubic filter before rescaling and normalizing RGB."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Raw RGB images require Pillow and NumPy") from exc
    source = Image.fromarray(image.permute(1, 2, 0).contiguous().cpu().numpy())

    def resize(height, width):
        result = source.resize((width, height), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(result)).permute(2, 0, 1).float().div_(255.)

    return resize(side, side), resize(*resized)


def _float_views(image, side, resized):
    """Resize normalized research tensors without breaking the autograd path."""
    def resize(size):
        if image.shape[-2:] == size:
            return image
        return F.interpolate(image[None].float(), size=size, mode="bicubic",
                             align_corners=False, antialias=True)[0].to(image.dtype)

    return resize((side, side)), resize(resized)


class LlavaNextProcessor(LlavaProcessor):
    """Expand interleaved text, CHW images and TCHW frame stacks into a padded batch."""

    def __init__(self, config: LlavaNextConfig, tokenizer=None):
        super().__init__(config, tokenizer)

    def _views(self, image):
        vision = self.config.vision_config
        if image.ndim != 3 or not image.numel() or image.size(0) != vision.num_channels:
            raise ValueError("Expected one nonempty CHW image")
        layout = image_layout(self.config, *image.shape[-2:])
        side = vision.image_size
        if image.dtype == torch.uint8 and image.size(0) == 3:
            base, detail = _rgb_views(image, side, layout.resized)
            canvas = detail.new_zeros((3, *layout.canvas))
        elif image.is_floating_point() and image.isfinite().all():
            base, detail = _float_views(image, side, layout.resized)
            canvas = detail.new_zeros((image.size(0), *layout.canvas))
            if image.size(0) == 3:
                # Pad with black in normalized RGB coordinates.
                canvas[:] = (-detail.new_tensor(_MEAN) / detail.new_tensor(_STD))[:, None, None]
        else:
            raise ValueError("Supply uint8 RGB or finite normalized floating-point pixels")
        h, w = layout.resized
        top, left = (layout.canvas[0] - h) // 2, (layout.canvas[1] - w) // 2
        canvas[:, top:top + h, left:left + w] = detail
        patches = canvas.unfold(1, side, side).unfold(2, side, side)
        tiles = patches.permute(1, 2, 0, 3, 4).flatten(0, 1)
        pixels = torch.cat((base[None], tiles))
        if image.dtype == torch.uint8:
            mean, std = (pixels.new_tensor(v)[None, :, None, None] for v in (_MEAN, _STD))
            pixels = (pixels - mean) / std
        return pixels.to(image.device), layout

    def preprocess(self, image: Tensor) -> Tensor:
        """Return the square overview followed by row-major detail tiles."""
        return self._views(image)[0]

    def __call__(self, rows, *, answers=None, device=None, padding_side="left"):
        """Keep image occurrences in batch order and supervise only answer suffixes."""
        if not rows or answers is not None and len(answers) != len(rows):
            raise ValueError("Provide rows and one optional answer per row")
        if padding_side not in ("left", "right"):
            raise ValueError("Choose left or right padding")
        tokens, labels, images, sizes = [], [], [], []
        for index, row in enumerate(rows):
            ids = []
            for part in row:
                if not isinstance(part, Tensor) or part.ndim <= 1:
                    ids.extend(self._text(part))
                    continue
                if part.ndim not in (3, 4) or not part.numel():
                    raise ValueError("Expected a CHW image or a TCHW frame stack")
                for image in (part,) if part.ndim == 3 else part:
                    pixels, layout = self._views(image)
                    images.append(pixels)
                    sizes.append(layout.size)
                    ids.extend([self.config.image_token_id] * layout.tokens)
            answer = self._text(answers[index]) if answers is not None else []
            if not ids or answers is not None and not answer:
                raise ValueError("Prompts and supervised answers must be nonempty")
            tokens.append(ids + answer)
            labels.append([-100] * len(ids) + answer)

        width = max(map(len, tokens))
        pad = self.config.pad_token_id
        if pad is None and any(len(ids) != width for ids in tokens):
            raise ValueError("Batching ragged prompts requires pad_token_id")

        def batch(sequences, fill):
            result = []
            for sequence in sequences:
                padding = [fill] * (width - len(sequence))
                result.append(padding + sequence if padding_side == "left" else sequence + padding)
            return torch.tensor(result, device=device)

        output = dict(input_ids=batch(tokens, pad), attention_mask=batch([[True] * len(t) for t in tokens], False))
        if answers is not None:
            output["labels"] = batch(labels, -100)
        if images:
            # Padding lives exclusively on the tile axis. A zero image is valid data.
            target = output["input_ids"].device
            output["image_sizes"] = torch.tensor(sizes, dtype=torch.long, device=target)
            output["pixel_values"] = torch.nn.utils.rnn.pad_sequence(
                [image.to(target) for image in images], batch_first=True,
            )
        return output
