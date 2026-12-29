"""Idefics3 token expansion, image splitting and mixed-batch packing.

The released preprocessing recipe uses RGB, Lanczos resampling, four
vision canvases on the longer axis and normalization to [-1, 1].
https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/preprocessor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/image_processing_idefics3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/processing_idefics3.py

Only the raw RGB path requires Pillow and NumPy. The caller controls
tokenization and chat formatting. No tokenizer is downloaded or executed
from checkpoint metadata.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .configuration_idefics3 import Idefics3Config


@dataclass(frozen=True)
class Idefics3Views:
    """Row-major detail crops followed by a single global image."""

    pixels: Tensor
    mask: Tensor
    rows: int
    columns: int

    def template(self, image_seq_len: int) -> str:
        """Return the image portion of the upstream prompt before tokenization."""
        boundary = "<fake_token_around_image>"
        visual = "<image>" * image_seq_len
        detail = []
        for row in range(1, self.rows + 1):
            detail.append("".join(
                f"{boundary}<row_{row}_col_{col}>{visual}" for col in range(1, self.columns + 1)
            ))
        local = "\n".join(detail) + "\n\n" if detail else ""
        return f"{local}{boundary}<global-img>{visual}{boundary}"


class Idefics3Processor:
    """Pack interleaved token sequences, normalized CHW tensors and raw RGB.

    Pass a tokenizer with encode(text, add_special_tokens=False) to render
    the reference image tags. Token-only research batches without a tokenizer
    use bare image runs for single views. Tiled images always require tags.
    Text segments must already include any BOS, EOS or chat delimiters.
    """

    def __init__(self, config: Idefics3Config, tokenizer=None, *, longest_edge: int | None = None):
        self.config = config
        self.side = config.vision_config.image_size
        self.longest_edge = 4 * self.side if longest_edge is None else longest_edge
        self.tokenizer = tokenizer
        if type(self.longest_edge) is not int or not 1 <= self.longest_edge <= 4096:
            raise ValueError("Choose a positive RGB longest edge up to 4096 pixels")
        if tokenizer is not None and self._encode("<image>") != [config.image_token_id]:
            raise ValueError("Tokenizer and model disagree about the image token ID")

    def _encode(self, text):
        if self.tokenizer is None:
            raise ValueError("Text strings and tiled images require a tokenizer")
        # The standalone tokenizers binding returns Encoding. Transformers
        # tokenizers and local test doubles return the ID sequence directly.
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return list(getattr(encoded, "ids", encoded))

    def _rgb(self, image: Tensor) -> Idefics3Views:
        """Apply the two Lanczos resizes before splitting into square views."""
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Install coai-core[vision] for raw Idefics3 RGB input") from exc
        if image.shape[0] != 3:
            raise ValueError("Raw Idefics3 input must be uint8 RGB")
        side, edge = self.side, self.longest_edge
        source = Image.fromarray(image.permute(1, 2, 0).contiguous().cpu().numpy())
        ratio = source.width / source.height
        short = int(edge / ratio) if ratio >= 1 else int(edge * ratio)
        short = max(1, short + short % 2)
        size = (edge, short) if ratio >= 1 else (short, edge)
        image = source.resize(size, Image.Resampling.LANCZOS)

        # The reference rounds the long axis up to a whole canvas before
        # deriving the short axis again from the intermediate aspect ratio.
        ratio = image.width / image.height
        major = math.ceil(max(image.size) / side)
        minor = int(major * side / ratio) if ratio >= 1 else int(major * side * ratio)
        minor = max(1, math.ceil(minor / side))
        rows, columns = (minor, major) if ratio >= 1 else (major, minor)
        aligned = image.resize((columns * side, rows * side), Image.Resampling.LANCZOS)
        views = []
        if rows * columns > 1:
            for y in range(0, aligned.height, side):
                for x in range(0, aligned.width, side):
                    views.append(aligned.crop((x, y, x + side, y + side)))
        else:
            rows = columns = 0
        views.append(aligned.resize((side, side), Image.Resampling.LANCZOS))
        rgb = torch.from_numpy(np.stack([np.asarray(view) for view in views]))
        pixels = (rgb.permute(0, 3, 1, 2).contiguous().float() / 255. - 0.5) / 0.5
        return Idefics3Views(pixels, torch.ones((len(views), side, side), dtype=torch.bool), rows, columns)

    def views(self, image: Tensor) -> Idefics3Views:
        """Split uint8 RGB or pad a normalized patch canvas on the right and bottom."""
        if (image.ndim != 3 or not image.numel()
                or image.size(0) != self.config.vision_config.num_channels):
            raise ValueError("Expected a nonempty image [channels, height, width]")
        if image.dtype == torch.uint8:
            return self._rgb(image)
        h, w = image.shape[-2:]
        if (not image.is_floating_point() or max(h, w) > self.side
                or not torch.isfinite(image).all() or not image.ne(0).any()):
            raise ValueError("A normalized image must fit one canvas, be finite and differ from zero padding")
        pad = (0, self.side - w, 0, self.side - h)
        pixels = F.pad(image, pad)[None]
        mask = F.pad(image.new_ones((1, h, w), dtype=torch.bool), pad)
        return Idefics3Views(pixels, mask, 0, 0)

    def _text(self, part):
        if isinstance(part, str):
            part = self._encode(part)
        if isinstance(part, Tensor) and part.ndim == 1:
            part = part.tolist()
        if not isinstance(part, (list, tuple)) or any(
            type(x) is not int or not 0 <= x < self.config.vocab_size
            or x == self.config.image_token_id for x in part
        ):
            raise ValueError("Text must consist of ordinary vocabulary IDs")
        return list(part)

    def __call__(self, rows, *, answers=None, device=None):
        """Left-pad prompts and supervise only the optional answer suffixes."""
        if not rows or (answers is not None and len(answers) != len(rows)):
            raise ValueError("Provide a nonempty batch and one optional answer per prompt")
        tokens, labels, media = [], [], []
        marker = self.config.image_token_id
        for i, row in enumerate(rows):
            ids, items = [], []
            for part in row:
                if not isinstance(part, Tensor) or part.ndim == 1:
                    ids.extend(self._text(part))
                    continue
                views = self.views(part)
                items.append(views)
                # Keep the full canvas and pixel mask. Only complete patches
                # count towards the connector's image-token block.
                image_tokens = self.config.image_tokens_for_size(*views.pixels.shape[-2:])
                if self.tokenizer is not None or views.rows:
                    expansion = self._encode(views.template(image_tokens))
                    if (expansion.count(marker) != image_tokens * len(views.pixels)
                            or any(type(x) is not int or not 0 <= x < self.config.vocab_size for x in expansion)):
                        raise ValueError("Invalid image expansion from tokenizer")
                    ids.extend(expansion)
                else:
                    ids.extend([marker] * image_tokens)
            answer = self._text(answers[i]) if answers is not None else []
            if not ids or (answers is not None and not answer):
                raise ValueError("Prompts and supervised answers must be nonempty")
            tokens.append(ids + answer)
            labels.append([-100] * len(ids) + answer)
            media.append(items)

        width = max(map(len, tokens))
        pad = self.config.pad_token_id
        if pad is None and any(len(ids) != width for ids in tokens):
            raise ValueError("Set pad_token_id to batch ragged prompts")

        def padded(values, fill):
            data = [[fill] * (width - len(ids)) + ids for ids in values]
            return torch.tensor(data, dtype=torch.long, device=device)

        result = dict(input_ids=padded(tokens, pad))
        # Test validity by index. A valid text token can equal the pad ID.
        sizes = torch.tensor(list(map(len, tokens)), device=device)
        result["attention_mask"] = torch.arange(width, device=device) >= width - sizes[:, None]
        if answers is not None:
            result["labels"] = padded(labels, -100)
        count = max(sum(len(v.pixels) for v in items) for items in media)
        if count:
            shape = (len(rows), count, self.config.vision_config.num_channels, self.side, self.side)
            pixels = torch.zeros(shape, device=device, dtype=torch.float32)
            mask = torch.zeros((*shape[:2], self.side, self.side), device=device, dtype=torch.bool)
            for row, items in enumerate(media):
                start = 0
                for view in items:
                    stop = start + len(view.pixels)
                    pixels[row, start:stop] = view.pixels
                    mask[row, start:stop] = view.mask
                    start = stop
            result.update(pixel_values=pixels, pixel_attention_mask=mask)
        return result
