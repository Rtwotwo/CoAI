"""Content-aware, indivisible image spans for causal prefix reuse.

https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)


def plan_prefix(model, prompt, block_size, *, device=None, image_hints=None):
    """Assign the exact preprocessed pixels to each row-major image span."""
    if "input_ids" not in prompt or prompt.keys() - {"input_ids", "attention_mask", "pixel_values"}:
        raise ValueError("Prefix reuse accepts unlabelled LLaVA processor prompts")
    if device is None:
        device = model.embedding.weight.device
    ids, valid, _, physical = prompt_metadata(prompt, device)
    if ((ids < 0) | (ids >= model.config.vocab_size)).any():
        raise ValueError("Prompt ID outside the vocabulary")
    pixels = prompt.get("pixel_values")
    model.validate_media(ids, valid, pixels, None, device=device)
    width = model.config.image_seq_length
    marker = model.config.image_token_id
    rows, slot = [], 0
    for i, row in enumerate(ids):
        tokens = row[valid[i]].tolist()
        blocks = []
        start = 0
        while start < len(tokens):
            if tokens[start] == marker:
                stop = start + width
                image = pixels[slot:slot + 1]
                key = prepared_identity(image_hints, start, stop)
                if key is None:
                    key = block_identity([], kind="image", grid=(width,), pixels=image)
                blocks.append(PrefixBlock(stop, key, "image", pixels=image))
                slot += 1
            else:
                stop = start + 1
                while stop < min(start + block_size, len(tokens)) and tokens[stop] != marker:
                    stop += 1
                blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop])))
            start = stop
        rows.append(PrefixRow(prompt["input_ids"][i, physical[i]], tuple(blocks)))
    return rows, physical


def cached_suffix(model, row, matched, features, namespace):
    """Reuse independent CLIP projections even across different text prefixes."""
    start = row.blocks[matched - 1].stop if matched else 0
    inputs = {"input_ids": row.ids[None, start:]}
    images = [ProjectedInput(b.pixels, (model.config.image_seq_length,), b.identity)
              for b in row.blocks[matched:] if b.kind == "image"]
    if images:
        def encode(missing):
            return model.get_image_features(torch.cat([item.pixels for item in missing])).unbind()

        packed = features.project(namespace, images, encode)
        inputs["image_hidden_states"] = packed.unflatten(0, (len(images), -1))
    return inputs
