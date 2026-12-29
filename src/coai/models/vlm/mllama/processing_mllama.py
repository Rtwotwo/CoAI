"""Tile normalized image tensors and route text positions to image groups.

Grid selection and packing
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/image_processing_mllama.py
Image marker semantics
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/processing_mllama.py
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .configuration_mllama import MllamaConfig, MllamaVisionConfig


def choose_grid(height: int, width: int, config: MllamaVisionConfig) -> tuple[int, int]:
    """Prefer the smallest fitting upscale, otherwise the largest feasible downscale."""
    if height < 1 or width < 1:
        raise ValueError("Images cannot have empty spatial dimensions")
    size = config.image_size

    def preference(shape):
        rows, cols = shape
        scale = min(rows * size / height, cols * size / width)
        return (0, scale, rows * cols) if scale >= 1 else (1, -scale, rows * cols)

    return min(config.supported_aspect_ratios, key=preference)


def tile_image(image: Tensor, config: MllamaVisionConfig) -> tuple[Tensor, int]:
    """Fit a normalized CHW tensor on a canvas and emit row-major square tiles.

    Padding uses zero in the caller's normalized space. The resize remains
    differentiable and uses bilinear antialiased tensor interpolation.
    """
    if (image.ndim != 3 or image.size(0) != config.num_channels
            or not image.is_floating_point() or not image.numel()):
        raise ValueError("Expected a nonempty normalized CHW image")
    channels, height, width = image.shape
    rows, cols = choose_grid(height, width, config)
    side = config.image_size
    h = min(rows * side, max(side, height))
    w = min(cols * side, max(side, width))
    if w * height < h * width:
        h = max(1, math.floor(height * w / width))
    else:
        w = max(1, math.floor(width * h / height))
    if (h, w) != (height, width):
        image = F.interpolate(
            image[None].float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True,
        )[0].to(image.dtype)
    canvas = F.pad(image, (0, cols * side - w, 0, rows * side - h))
    grid = canvas.reshape(channels, rows, side, cols, side)
    tiles = grid.permute(1, 3, 0, 2, 4).reshape(rows * cols, channels, side, side)
    return tiles, 1 + config.supported_aspect_ratios.index((rows, cols))


def image_routes(
    ids: Tensor, valid: Tensor, active: Tensor, marker: int, *, slot_ids: Tensor | None = None,
) -> Tensor:
    """Build visibility over the physical image grid or directly over stored tiles.

    Without slot_ids return [batch, text, images, tiles] for explicit
    restrictions. With slot_ids map each retained tile to its image
    before testing marker intervals. This produces [batch, text, width]
    directly, avoiding a full grid mask followed by a gather. The extra
    columns of shorter rows have slot -1 and remain invisible.

    A text position sees the most recent run of adjacent image markers.
    Within a run the first marker sees its own image, the second sees both,
    and so on. Padding gaps do not end a run. Text before any marker has
    no visual connection.
    """
    batch, width = ids.shape
    images = active.size(1)
    marks = valid & (ids == marker)
    present = active.any(-1)
    counts = marks.sum(-1)
    ordinal = torch.arange(images, device=ids.device)
    if not torch.equal(present, ordinal[None] < counts[:, None]) or (counts > images).any():
        raise ValueError("Each image marker must correspond to one packed image in its own row")
    seen = marks.long().cumsum(1)
    # The number of markers consumed at the previous ordinary token marks
    # the beginning of a new run when another marker arrives.
    consumed = torch.where(valid & ~marks, seen, 0).cummax(1).values
    starts = torch.where(marks, consumed, 0).cummax(1).values
    if slot_ids is not None:
        # Validate marker counts above even when no explicit mask is
        # requested. Empty image rows and full-grid padding both matter.
        index = slot_ids.clamp_min(0)
        present = active.flatten(1).gather(1, index) & (slot_ids >= 0)
        images_at_slot = torch.div(index, active.size(2), rounding_mode="floor")[:, None]
        live = (images_at_slot >= starts[:, :, None]) & (images_at_slot < seen[:, :, None])
        return live & present[:, None] & valid[:, :, None]
    slots = ordinal.view(1, 1, images)
    route = (slots >= starts[:, :, None]) & (slots < seen[:, :, None])
    return route[:, :, :, None] & active[:, None, :, :] & valid.view(batch, width, 1, 1)


class MllamaProcessor:
    """Build left-padded examples from interleaved IDs and normalized images.

    A row is a sequence of text ID lists and image tensors. One image
    contributes a single marker to the language sequence, independent of
    tile count. Supply BOS, task delimiters and EOS through the tokenizer.
    """

    def __init__(self, config: MllamaConfig):
        self.config = config

    def _text(self, values):
        values = list(values)
        if any(type(i) is not int or not 0 <= i < self.config.vocab_size for i in values):
            raise ValueError("Expected ordinary output-vocabulary token IDs")
        return values

    def images(self, rows: Sequence[Sequence[Tensor]], *, device=None):
        """Pack a batch of image lists without coupling it to any question."""
        cfg = self.config.vision_config
        count = max(map(len, rows), default=0)
        if not count:
            raise ValueError("At least one image is required")
        first = next(x for row in rows for x in row)
        device = first.device if device is None else device
        shape = (len(rows), count, cfg.max_num_tiles)
        pixels = torch.zeros(
            *shape, cfg.num_channels, cfg.image_size, cfg.image_size, dtype=first.dtype, device=device,
        )
        ids = torch.zeros(shape[:2], dtype=torch.long, device=device)
        active = torch.zeros(shape, dtype=torch.bool, device=device)
        for row, items in enumerate(rows):
            for col, image in enumerate(items):
                tiles, ratio = tile_image(image.to(device), cfg)
                pixels[row, col, :len(tiles)] = tiles
                active[row, col, :len(tiles)] = True
                ids[row, col] = ratio
        return dict(pixel_values=pixels, aspect_ratio_ids=ids, aspect_ratio_mask=active)

    def _pack(self, rows, answers, device):
        if not rows or any(not row for row in rows):
            raise ValueError("Expected at least one valid token in every prompt")
        if answers is not None and len(answers) != len(rows):
            raise ValueError("Provide one answer per prompt")
        tokens, labels = [], []
        for i, row in enumerate(rows):
            target = [] if answers is None else self._text(answers[i])
            if answers is not None and not target:
                raise ValueError("Empty supervised answer")
            tokens.append(row + target)
            labels.append([-100] * len(row) + target)
        width = max(map(len, tokens))

        def padded(values, fill):
            data = [[fill] * (width - len(row)) + row for row in values]
            return torch.tensor(data, dtype=torch.long, device=device)

        batch = {
            "input_ids": padded(tokens, self.config.text_config.pad_token_id or 0),
            "attention_mask": padded([[1] * len(row) for row in tokens], 0).bool(),
        }
        if answers is not None:
            batch["labels"] = padded(labels, -100)
        return batch

    def questions(self, memory, prompts: Sequence[Sequence[int]]):
        """Ask one question per prepared row, placing all images together first."""
        active = memory.tile_mask
        if len(prompts) != len(active):
            raise ValueError("Select one visual memory row per question")
        counts = active.any(-1).sum(-1).tolist()
        marker = self.config.image_token_id
        ids = [[marker] * n + self._text(text) for n, text in zip(counts, prompts, strict=True)]
        batch = self._pack(ids, None, active.device)
        routes = image_routes(batch["input_ids"], batch["attention_mask"], active, marker)
        return dict(**batch, memory=memory, cross_attention_mask=routes)

    def split_rows(self, rows, *, image_types=(Tensor,)):
        """Resolve image markers without allocating any rectangular canvases."""
        tokens, images = [], []
        for row in rows:
            parts, media = [], []
            for part in row:
                if isinstance(part, image_types):
                    media.append(part)
                    parts.append(self.config.image_token_id)
                else:
                    parts.extend(self._text(part))
            tokens.append(parts)
            images.append(media)
        return tokens, images

    def __call__(self, rows, *, answers=None, device=None):
        tokens, images = self.split_rows(rows)
        visual = self.images(images, device=device) if any(images) else {}
        if visual:
            device = visual["pixel_values"].device
        batch = self._pack(tokens, answers, device)
        if visual:
            batch["cross_attention_mask"] = image_routes(
                batch["input_ids"], batch["attention_mask"], visual["aspect_ratio_mask"],
                self.config.image_token_id,
            )
        return {**batch, **visual}
