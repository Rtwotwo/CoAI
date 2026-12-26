"""Interleaved image markers, compact hybrid coordinates and PrefixLM labels.

https://github.com/Tier-Flow/LoopVL/blob/main/runtime/hrm_penguin/recurrent/positions.py
https://github.com/Tier-Flow/LoopVL/blob/main/runtime/hrm_penguin/generation.py

CoAI accepts normalized tensors with complete patches. One text header can
precede multiple grids and an instruction. Each new grid begins at the
logical coordinate immediately after its predecessor's longest axis.
"""

from dataclasses import dataclass
from collections.abc import Sequence

import torch
from torch import Tensor

from .configuration_loopvl import LoopVLConfig


@dataclass(frozen=True)
class LoopVLImageFeatures:
    """Packed visual features and the retained grids, independent of any question."""

    features: Tensor
    grids: tuple[tuple[int, int], ...]
    revision: tuple

    def select(self, indices: Sequence[int]):
        """Select image rows in request order, allowing repeated questions."""
        if not indices or any(type(i) is not int or i < 0 or i >= len(self.grids) for i in indices):
            raise ValueError("Invalid image indices")
        pieces = self.features.split([h * w for h, w in self.grids])
        return type(self)(torch.cat([pieces[i] for i in indices]), tuple(self.grids[i] for i in indices), self.revision)


def layout(input_ids, valid, prefix, counts, grids, header_lengths, marker):
    """Construct rotary coordinates without advancing the text clock by image area.

    Physical columns include left padding and all patches. Both axes advance
    together on ordinary tokens. Keeping the instruction mask independent of
    the answer is essential for safe visual-gate conditioning.
    """
    if len(counts) != len(valid) or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != len(grids):
        raise ValueError("Expected one valid image count per row")
    if len(header_lengths) != len(valid) or any(type(h) is not int or h < 0 for h in header_lengths):
        raise ValueError("Expected one nonnegative header length per row")
    device = input_ids.device
    pos = (valid.long().cumsum(1) - 1).masked_fill(~valid, 0)
    axes = pos.unsqueeze(0).expand(2, -1, -1).clone()
    instruction = prefix.clone()
    visual = input_ids == marker
    if (visual & ~prefix).any():
        raise ValueError("Image markers must belong to the visible prefix")
    cursor = valid.long().sum(1)
    image = 0
    for row, count in enumerate(counts):
        slots = prefix[row].nonzero(as_tuple=True)[0]
        start = header_lengths[row]
        if start > len(slots):
            raise ValueError("Header exceeds the prefix")
        physical = start
        logical = start
        for h, w in grids[image:image + count]:
            block = slots[physical:physical + h*w]
            if len(block) != h*w or not visual[row, block].all():
                raise ValueError("Each image needs one uninterrupted grid of marker tokens")
            patch = torch.arange(h*w, device=device)
            axes[0, row, block] = logical + patch // w
            axes[1, row, block] = logical + patch % w
            logical += max(h, w)
            physical += h*w
        if visual[row].sum() != physical - start:
            raise ValueError("Image markers and projected patch count disagree")
        instruction[row, slots[:physical]] = False
        tail = valid[row] & (pos[row] >= physical)
        axes[:, row, tail] -= physical - logical
        cursor[row] -= physical - logical
        image += count
    return axes, cursor, instruction, visual


class LoopVLProcessor:
    """Pack image batches, headers and questions without a tokenizer dependency.

    Inputs are CHW tensors in the user's normalized color space. To reproduce
    a specific checkpoint, apply the corresponding image resizing and
    normalization before calling this adapter. No hidden resampling occurs.
    """

    def __init__(self, config: LoopVLConfig):
        self.config = config

    def images(self, images, *, merge_size=1, device=None):
        """Pack patches in block-major order for the Penguin merge operation."""
        cfg = self.config.vision_config
        if type(merge_size) is not int or merge_size < 1 or not images:
            raise ValueError("Provide images and a positive integer merge size")
        tiles, grids = [], []
        p, m = cfg.patch_size, merge_size
        for image in images:
            if (not isinstance(image, Tensor) or image.ndim != 3 or image.size(0) != cfg.num_channels
                    or not image.is_floating_point() or not image.numel()
                    or image.size(1) % (p*m) or image.size(2) % (p*m)):
                raise ValueError("Expected floating CHW images divisible by patch and merge size")
            h, w = image.size(1) // p, image.size(2) // p
            blocks = image.to(device).reshape(cfg.num_channels, h//m, m, p, w//m, m, p)
            tiles.append(blocks.permute(1, 4, 2, 5, 0, 3, 6).reshape(h*w, -1))
            grids.append((h, w, m))
        return dict(pixel_values=torch.cat(tiles), grids=tuple(grids))

    def _text(self, ids):
        ids = list(ids)
        if any(type(token) is not int or not 0 <= token < self.config.vocab_size for token in ids):
            raise ValueError("Expected text vocabulary IDs")
        return ids

    def __call__(
        self, questions, *, images=None, headers=None, answers=None, image_features=None,
        image_counts=None, merge_size=1, device=None,
    ):
        """Build left-padded training or inference inputs.

        images is a list of image lists, one per question. For reused
        features, supply image_counts if any request has zero or multiple
        images. Headers and answers contain token IDs including delimiters.
        """
        n = len(questions)
        if (not n or any(group is not None and len(group) != n
                         for group in (headers, images, answers, image_counts))):
            raise ValueError("Expected one aligned entry per question")
        payload = {}
        if image_features is not None:
            if images is not None or not isinstance(image_features, LoopVLImageFeatures):
                raise ValueError("Use either packed image features or image tensors")
            counts = (1,) * n if image_counts is None else tuple(image_counts)
            areas = [h*w for h, w in image_features.grids]
            device = image_features.features.device
            payload["image_features"] = image_features
        else:
            if image_counts is not None:
                raise ValueError("Raw image counts are inferred from the rows")
            counts = tuple(map(len, images)) if images is not None else (0,) * n
            areas = []
            if sum(counts):
                raw = [img for row in images for img in row]
                payload = self.images(raw, device=device, merge_size=merge_size)
                areas = [(h//m)*(w//m) for h, w, m in payload["grids"]]
                device = payload["pixel_values"].device
        if any(type(c) is not int or c < 0 for c in counts) or sum(counts) != len(areas):
            raise ValueError("Image counts must partition the packed features")
        rows, targets, segments, sizes = [], [], [], []
        index = 0
        for i, words in enumerate(questions):
            header = [] if headers is None else self._text(headers[i])
            sizes.append(len(header))
            markers = [self.config.image_token_id] * sum(areas[index:index + counts[i]])
            index += counts[i]
            prompt = header + markers + self._text(words)
            answer = [] if answers is None else self._text(answers[i])
            if not prompt or (answers is not None and not answer):
                raise ValueError("Empty prompt or supervised answer")
            rows.append(prompt + answer)
            targets.append([-100] * len(prompt) + answer)
            segments.append([0] * len(prompt) + [1] * len(answer))
        width = max(map(len, rows))

        def pad(items, fill):
            return torch.tensor([[fill] * (width - len(row)) + row for row in items],
                                dtype=torch.long, device=device)

        data = dict(
            input_ids=pad(rows, self.config.text_config.pad_token_id or 0),
            attention_mask=pad([[1] * len(row) for row in rows], 0).bool(),
            token_type_ids=pad(segments, 0), header_lengths=tuple(sizes), image_counts=counts, **payload,
        )
        if answers is not None:
            data["labels"] = pad(targets, -100)
        return data
