"""Atomic AnyRes spans for content-aware KV and projected feature reuse.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import dataclass

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prompt_metadata
from .anyres import batch_layouts, validate_spans


@dataclass(frozen=True)
class _Row(PrefixRow):
    """Row-local images in occurrence order, excluding tile-axis padding."""

    images: tuple[ProjectedInput, ...]

    def remaining(self, matched):
        start = self.blocks[matched - 1].stop if matched else 0
        consumed = sum(block.kind == "image" for block in self.blocks[:matched])
        images = self.images[consumed:]
        inputs = {"input_ids": self.ids[None, start:]}
        if images:
            inputs["image_sizes"] = self.ids.new_tensor([image.grid for image in images])
        return inputs, images

    def suffix(self, matched):
        inputs, images = self.remaining(matched)
        if images:
            inputs["pixel_values"] = torch.cat([image.pixels for image in images])
        return inputs


def plan_prefix(model, prompt, block_size):
    """Validate the entire prompt before looking up even a complete cache hit."""
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_sizes"}
    if "input_ids" not in prompt or prompt.keys() - allowed:
        raise ValueError("Cache only unlabelled LLaVA-NeXT processor prompts")
    ids, valid, _, physical = prompt_metadata(prompt, model.embedding.weight.device)
    if ((ids < 0) | (ids >= model.config.vocab_size)).any():
        raise ValueError("Prompt ID outside the vocabulary")
    pixels, sizes = prompt.get("pixel_values"), prompt.get("image_sizes")
    if (pixels is None) != (sizes is None):
        raise ValueError("Prefix reuse needs both image_sizes and pixel_values")
    layouts = batch_layouts(model.config, sizes) if sizes is not None else ()
    marker = model.config.image_token_id
    validate_spans(ids, valid, marker, layouts)
    groups = model.tile_groups(pixels, layouts) if layouts else ()
    rows, slot = [], 0
    for i, row in enumerate(ids):
        tokens = row[valid[i]].tolist()
        blocks, images = [], []
        start = 0
        while start < len(tokens):
            if tokens[start] == marker:
                layout, tiles = layouts[slot], groups[slot]
                stop = start + layout.tokens
                # Different aspect ratios can produce identical tiles and token
                # counts but place their retained patches at different coordinates.
                key = block_identity([], kind="image", grid=layout.size + layout.canvas, pixels=tiles)
                images.append(ProjectedInput(tiles, layout.size, key))
                blocks.append(PrefixBlock(stop, key, "image", pixels=tiles))
                slot += 1
            else:
                stop = start + 1
                while stop < min(start + block_size, len(tokens)) and tokens[stop] != marker:
                    stop += 1
                blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop])))
            start = stop
        rows.append(_Row(prompt["input_ids"][i, physical[i]], tuple(blocks), tuple(images)))
    return rows, physical


def cached_suffix(model, row, matched, features, namespace):
    """Encode unique missed images and restore variable-length blocks in original order."""
    inputs, images = row.remaining(matched)
    if images:
        def encode(missing):
            pixels = torch.cat([image.pixels for image in missing])
            sizes = torch.tensor([image.grid for image in missing], dtype=torch.long)
            return model.get_image_features(pixels, sizes)

        inputs["image_hidden_states"] = features.project(namespace, images, encode)
    return inputs
