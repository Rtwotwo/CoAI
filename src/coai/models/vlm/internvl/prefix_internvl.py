"""Packed InternVL tiles form independent units of projection and causal KV reuse.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/processing_internvl.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)


def image_slots(config, ids, valid, count):
    """Validate physical runs before either packing the prompt or scattering features."""
    if ((ids < 0) | (ids >= config.vocab_size)).any():
        raise ValueError("Token outside the vocabulary")
    markers = ids == config.image_token_id
    if (markers & ~valid).any():
        raise ValueError("Image tokens cannot occupy masked slots")
    length = config.image_seq_length
    if count == 0:
        if markers.any():
            raise ValueError("Image tokens require pixels or projected image features")
        return markers
    rows, columns = markers.nonzero(as_tuple=True)
    if len(rows) != count * length:
        raise ValueError("Image token count must match the number of packed tiles")
    # Matching the global count alone can split one tile across adjacent rows.
    if ((rows[::length] != rows[length - 1::length]).any()
            or (columns[length - 1::length] - columns[::length] != length - 1).any()):
        raise ValueError("Each tile requires a contiguous block of image tokens within one row")
    return markers


def prefix_rows(model, prompt, block_size, *, device=None, image_hints=None):
    """Keep each tile whole and hash its normalized pixels, including the thumbnail."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected a positive prefix block size")
    if "input_ids" not in prompt or prompt.keys() - {"input_ids", "attention_mask", "pixel_values"}:
        raise ValueError("Cache only processor prompts without labels or explicit positions")
    if device is None:
        device = model.embedding.weight.device
    host, valid, _, physical = prompt_metadata(prompt, device)
    config = model.config
    if config.dynamic_rope and (valid.sum(1) > config.text_config.max_position_embeddings).any():
        raise ValueError("Dynamic RoPE beyond the base context depends on the full prompt length")
    pixels = prompt.get("pixel_values")
    count = 0 if pixels is None else model.check_tiles(pixels, device=device)
    image_slots(config, host, valid, count)
    marker = config.image_token_id
    rows, tile = [], 0
    for index, mask in enumerate(valid):
        tokens = host[index, mask].tolist()
        compact = prompt["input_ids"][index, physical[index]]
        blocks, start = [], 0
        while start < len(tokens):
            if tokens[start] == marker:
                stop = start + config.image_seq_length
                image = pixels[tile:tile + 1]
                identity = prepared_identity(image_hints, start, stop)
                if identity is None:
                    identity = block_identity([], kind="image", pixels=image)
                blocks.append(PrefixBlock(stop, identity, "image", pixels=image))
                tile += 1
            else:
                stop = min(start + block_size, len(tokens))
                if marker in tokens[start:stop]:
                    stop = tokens.index(marker, start, stop)
                blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop])))
            start = stop
        rows.append(PrefixRow(compact, tuple(blocks)))
    return rows, physical


def cached_inputs(model, row, matched, features, namespace):
    """Project unique unseen tiles once, then gather them in placeholder order."""
    start = row.blocks[matched - 1].stop if matched else 0
    inputs = {"input_ids": row.ids[None, start:]}
    tiles = [ProjectedInput(b.pixels, tuple(b.pixels.shape[-2:]), b.identity)
             for b in row.blocks[matched:] if b.kind == "image"]
    if tiles:
        def encode(missing):
            return model.get_image_features(torch.cat([item.pixels for item in missing])).unbind(0)

        packed = features.project(namespace, tiles, encode)
        inputs["image_hidden_states"] = packed.unflatten(0, (len(tiles), -1))
    return inputs
