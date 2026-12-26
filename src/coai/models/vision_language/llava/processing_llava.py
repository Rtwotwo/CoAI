"""Interleaved LLaVA 1.5 prompts with CLIP RGB preprocessing.

https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/preprocessor_config.json
https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/processor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/processing_llava.py
"""

import torch
from torch import Tensor

from .configuration_llava import LlavaConfig


class LlavaProcessor:
    """Pack rows of token sequences, strings, CHW images or ordered TCHW frames.

    Strings use a caller-supplied tokenizer. Include any desired BOS and chat
    delimiters in the text. Each frame is an independent LLaVA image.
    """

    def __init__(self, config: LlavaConfig, tokenizer=None):
        self.config = config
        self.tokenizer = tokenizer

    def _text(self, value):
        if isinstance(value, str):
            if self.tokenizer is None:
                raise ValueError("String segments require a tokenizer")
            encoded = self.tokenizer.encode(value, add_special_tokens=False)
            value = getattr(encoded, "ids", encoded)
        if isinstance(value, Tensor):
            value = value.tolist()
        ids = [value] if isinstance(value, int) else list(value)
        if any(type(i) is not int or not 0 <= i < self.config.vocab_size or i == self.config.image_token_id
               for i in ids):
            raise ValueError("Supply in-vocabulary text IDs and use image tensors for visual markers")
        return ids

    def preprocess(self, image: Tensor) -> Tensor:
        """Convert uint8 RGB via bicubic resize and center crop, or pass normalized CHW."""
        vision = self.config.vision_config
        side = vision.image_size
        if image.ndim != 3 or not image.numel() or image.size(0) != vision.num_channels:
            raise ValueError("Expected one nonempty CHW image")
        if image.is_floating_point():
            if image.shape[-2:] != (side, side) or not image.isfinite().all():
                raise ValueError("Supply finite normalized pixels at the configured CLIP resolution")
            return image
        if image.dtype != torch.uint8 or image.size(0) != 3:
            raise ValueError("Raw images must be uint8 RGB")
        try:
            from PIL import Image
            import numpy as np
        except ImportError as exc:
            raise ImportError("Raw RGB preprocessing needs Pillow and NumPy") from exc
        source = Image.fromarray(image.permute(1, 2, 0).contiguous().cpu().numpy())
        w, h = source.size
        size = (side, int(side * h / w)) if w <= h else (int(side * w / h), side)
        resized = source.resize(size, Image.Resampling.BICUBIC)
        left, top = (size[0] - side) // 2, (size[1] - side) // 2
        crop = resized.crop((left, top, left + side, top + side))
        rgb = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255.
        mean = rgb.new_tensor([0.48145466, 0.4578275, 0.40821073])
        std = rgb.new_tensor([0.26862954, 0.26130258, 0.27577711])
        return ((rgb - mean[:, None, None]) / std[:, None, None]).to(image.device)

    def __call__(self, rows, *, answers=None, device=None, padding_side="left"):
        """Expand each image, then pad prompts and supervise only answer IDs."""
        if not rows or answers is not None and len(answers) != len(rows):
            raise ValueError("Expected a nonempty batch and one optional answer per row")
        if padding_side not in ("left", "right"):
            raise ValueError("Choose left or right padding")
        tokens, labels, images = [], [], []
        for i, row in enumerate(rows):
            ids = []
            for part in row:
                if isinstance(part, Tensor) and part.ndim > 1:
                    if part.ndim not in (3, 4) or not part.numel():
                        raise ValueError("Expected CHW images or TCHW frames")
                    for image in (part,) if part.ndim == 3 else part:
                        images.append(self.preprocess(image))
                        ids.extend([self.config.image_token_id] * self.config.image_seq_length)
                else:
                    ids.extend(self._text(part))
            answer = [] if answers is None else self._text(answers[i])
            if not ids or answers is not None and not answer:
                raise ValueError("Prompts and supervised answers cannot be empty")
            tokens.append(ids + answer)
            labels.append([-100] * len(ids) + answer)

        width = max(map(len, tokens))
        pad = self.config.pad_token_id
        if pad is None and any(len(row) != width for row in tokens):
            raise ValueError("Set pad_token_id to batch unequal lengths")

        def padded(seq, fill):
            padding = [fill] * (width - len(seq))
            return padding + seq if padding_side == "left" else seq + padding

        result = {
            "input_ids": torch.tensor([padded(row, pad) for row in tokens], device=device, dtype=torch.long),
            "attention_mask": torch.tensor([padded([True] * len(row), False) for row in tokens], device=device),
        }
        if answers is not None:
            result["labels"] = torch.tensor([padded(row, -100) for row in labels], device=device, dtype=torch.long)
        if images:
            result["pixel_values"] = torch.stack([image.to(result["input_ids"].device) for image in images])
        return result
