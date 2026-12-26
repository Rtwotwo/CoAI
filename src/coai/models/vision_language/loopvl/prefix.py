"""Exact bidirectional prompt matching with independent visual reuse.

A recurrent visual anchor is conditioned on the entire question, as in
https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin/recurrent .
The same projected image can serve several questions. Their contextual
attention histories must never be shared until the entire prompt matches.
"""

from dataclasses import dataclass

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prompt_metadata
from ....generation.prefix.store import model_revision
from ...language.hrm_text.modeling_hrm_text import binary_mask
from .processing_loopvl import LoopVLImageFeatures, layout


@dataclass(frozen=True)
class _LoopRow(PrefixRow):
    """An indivisible language input plus its ordered independent image views."""

    images: tuple[ProjectedInput, ...]
    header: int

    def inputs(self):
        return dict(input_ids=self.ids[None], header_lengths=(self.header,), image_counts=(len(self.images),))

    def suffix(self, matched):
        if matched:
            raise ValueError("A LoopVL prompt cannot be split")
        inputs = self.inputs()
        if self.images:
            inputs.update(pixel_values=torch.cat([item.pixels for item in self.images]),
                          grids=tuple(item.grid for item in self.images))
        return inputs


def _split_images(model, pixels, grids):
    if pixels is None and grids is None:
        return (), ()
    if not isinstance(grids, (list, tuple)) or not grids or any(
        not isinstance(g, (tuple, list)) or len(g) != 3 or any(type(n) is not int or n < 1 for n in g)
        or g[0] % g[2] or g[1] % g[2] for g in grids
    ):
        raise ValueError("Expected positive divisible image grids")
    sizes = [h*w for h, w, _ in grids]
    cfg = model.config.vision_config
    if (not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point()
            or pixels.shape != (sum(sizes), cfg.num_channels * cfg.patch_size ** 2)
            or pixels.device != model.embedding.weight.device):
        raise ValueError("Packed pixels must agree with all image grids and the model device")
    views = tuple(ProjectedInput.image(x, tuple(g)) for x, g in zip(pixels.split(sizes), grids, strict=True))
    return views, tuple((h//m, w//m) for h, w, m in grids)


def plan_loop_prefix(model, prompt):
    """Validate raw processor output even on a putative exact hit."""
    if "input_ids" not in prompt or prompt.keys() - {
        "input_ids", "attention_mask", "token_type_ids", "pixel_values", "grids", "image_counts", "header_lengths"
    }:
        raise ValueError("Cache only raw processed LoopVL prompts without answers or feature banks")
    ids = prompt["input_ids"]
    host, valid, types, physical = prompt_metadata(prompt, model.embedding.weight.device)
    if ((host < 0) | (host > model.config.vocab_size)).any():
        raise ValueError("Expected valid input IDs on the model device")
    if types is not None and (binary_mask(types, host.shape, host.device, "token types") & valid).any():
        raise ValueError("Do not include answers in an image prompt")
    images, shapes = _split_images(model, prompt.get("pixel_values"), prompt.get("grids"))
    counts = tuple(prompt.get("image_counts", (0,) * len(ids)))
    headers = tuple(prompt.get("header_lengths", (0,) * len(ids)))
    _, cursor, _, _ = layout(host, valid, valid, counts, shapes, headers, model.config.image_token_id)
    if (cursor > model.config.text_config.max_position_embeddings).any():
        raise ValueError("Multimodal positions exceed the rotary limit")
    rows, offset = [], 0
    for row, (tokens, mask, count, header) in enumerate(zip(host, valid, counts, headers, strict=True)):
        values = tokens[mask].tolist()
        # Ordinary processor batches have left padding. Preserve support
        # for internal gaps by falling back to the original device gather.
        compact = ids[row, -len(values):] if mask[-len(values):].all() else ids[row, physical[row]]
        selected = images[offset:offset + count]
        offset += count
        # Every digest has a fixed width. Count and order are part of the
        # key, as is the header boundary that controls instruction pooling.
        key = block_identity(values, kind="loopvl", grid=(header, count))
        key += b"".join(item.identity for item in selected)
        block = PrefixBlock(compact.numel(), key, "image" if count else "text", media_count=count)
        rows.append(_LoopRow(compact, (block,), selected, header))
    return rows, physical


def cached_loop_inputs(model, row, matched, features, namespace):
    """Resolve projected image misses before any instruction-dependent operation."""
    if matched or not row.images:
        return row.suffix(matched)

    def encode(items):
        grids = tuple(x.grid for x in items)
        projected, shapes = model._encode(torch.cat([x.pixels for x in items]), grids)
        return projected.split([h*w for h, w in shapes])

    matrix = features.project(namespace, row.images, encode)
    shapes = tuple((h//m, w//m) for h, w, m in (x.grid for x in row.images))
    return dict(**row.inputs(), image_features=LoopVLImageFeatures(matrix, shapes, model_revision(model)))
