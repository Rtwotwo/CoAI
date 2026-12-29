"""Batch construction for image-conditioned PrefixLM supervision.

Source https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/paligemma/processing_paligemma.py

Callers supply normalized CHW tensors and tokenized questions, including
any task prefix and newline required by the selected tokenizer. Image
placeholders and BOS are inserted here. Answers can include an explicit
EOS or request one through append_eos.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from .configuration_paligemma import PaliGemmaConfig


class PaliGemmaProcessor:
    """Pack zero or more images per prompt in row-major order.

    Each item pairs one text prompt with either None, an image, or an
    [images, channels, size, size] tensor. The answer starts after the
    entire bidirectional prefix. Left padding preserves a common last
    input column for batched generation.
    """

    def __init__(self, config: PaliGemmaConfig):
        self.config = config

    def _tokens(self, values):
        if isinstance(values, Tensor):
            if values.ndim != 1:
                raise ValueError("Use one-dimensional token sequences")
            values = values.tolist()
        values = list(values)
        if any(type(x) is not int or x < 0 or x >= self.config.vocab_size
               or x == self.config.image_token_id for x in values):
            raise ValueError("Prompts and answers require ordinary text IDs")
        return values

    def __call__(
        self, prompts: Sequence[Sequence[int]], images: Sequence[Tensor | None] | None = None,
        *, answers: Sequence[Sequence[int]] | None = None, append_eos: bool = False, device=None,
    ) -> dict[str, Tensor]:
        if not len(prompts) or (images is not None and len(prompts) != len(images)):
            raise ValueError("Supply a nonempty batch with one image entry per prompt")
        if answers is not None and len(prompts) != len(answers):
            raise ValueError("Supply one answer per prompt")
        text = self.config.text_config
        vision = self.config.vision_config
        if append_eos and (answers is None or text.eos_token_id is None):
            raise ValueError("Appending EOS requires answers and a configured EOS")
        pixel_batches, rows, segments, labels = [], [], [], []
        for index, prompt in enumerate(prompts):
            item = images[index] if images is not None else None
            count = 0
            if item is not None:
                if item.ndim == 3:
                    item = item[None]
                expected = (vision.num_channels, vision.image_size, vision.image_size)
                if item.ndim != 4 or not item.is_floating_point() or item.shape[1:] != expected or not len(item):
                    raise ValueError(f"Expected normalized images with CHW shape {expected}")
                if device is None:
                    device = item.device
                pixel_batches.append(item.to(device))
                count = len(item)
            prefix = [self.config.image_token_id] * (count * vision.num_image_tokens)
            prefix.extend([text.bos_token_id, *self._tokens(prompt)])
            target = []
            if answers is not None:
                target = self._tokens(answers[index])
                if append_eos:
                    target.append(text.eos_token_id)
                if not target:
                    raise ValueError("Every supervised row needs a target token")
                labels.append([-100] * len(prefix) + target)
            rows.append(prefix + target)
            segments.append([0] * len(prefix) + [1] * len(target))

        width = max(map(len, rows))

        def pad(data, fill):
            values = [[fill] * (width - len(row)) + row for row in data]
            return torch.tensor(values, dtype=torch.long, device=device)

        result = {
            "input_ids": pad(rows, text.pad_token_id),
            "attention_mask": pad([[1] * len(row) for row in rows], 0).bool(),
            "token_type_ids": pad(segments, 0),
        }
        if labels:
            result["labels"] = pad(labels, -100)
        if pixel_batches:
            result["pixel_values"] = torch.cat(pixel_batches)
        return result
