"""Prefix-tree integration for Aya Vision image turns.

The cache stores complete layer history at reusable edges. A live decoder
gets a private, window-compacted view at issue time. Image projections
are independent of prior text, whereas contextual image KV is not.
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ....cache_utils import DecoderCache
from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.media import image_identities
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prompt_metadata
from ....generation.prefix.store import model_revision


@dataclass(frozen=True)
class _ProjectedCrops:
    """A short-lived feature batch with the backbone revision that produced it."""

    values: Tensor
    revision: tuple


def plan_rows(model, prompt, block_size, *, staging_bytes=0):
    """Partition text while retaining each complete projected crop as an edge."""
    if "input_ids" not in prompt or prompt.keys() - {
        "input_ids", "pixel_values", "attention_mask", "image_counts",
    }:
        raise ValueError("Provide an original Aya Vision processor batch")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected a positive text block size")
    cfg, ids = model.config, prompt["input_ids"]
    device = model.embedding.weight.device
    host, valid, _, physical = prompt_metadata(prompt, device)
    if ((~valid) & valid.long().cumsum(1).bool()).any():
        raise ValueError("Prefix-tree requests require contiguous left-padded inputs")
    if host.size(1) > cfg.max_position_embeddings or ((host < 0) | (host >= cfg.vocab_size)).any():
        raise ValueError("Invalid token ID or prompt length")
    pixels = prompt.get("pixel_values")
    vision = cfg.vision_config
    shape = (vision.num_channels, vision.image_size, vision.image_size)
    if pixels is not None and (
        pixels.ndim != 4 or pixels.shape[1:] != shape or not pixels.size(0)
        or not pixels.is_floating_point() or pixels.device != device
    ):
        raise ValueError("Expected normalized crops on the model device")
    model._validate_runs(host.eq(cfg.image_token_id), valid, prompt.get("image_counts"),
                         0 if pixels is None else len(pixels))
    staged = None
    if pixels is not None and staging_bytes:
        # Pixels are already flattened in request order. Transfer adjacent
        # crops across row boundaries without changing individual keys.
        staged = image_identities(pixels, None, list(range(len(pixels))), staging_bytes, projection=True)
    rows, image = [], 0
    for index, (tokens, mask) in enumerate(zip(host, valid, strict=True)):
        values = tokens[mask].tolist()
        start, blocks = 0, []
        while start < len(values):
            if values[start] == cfg.image_token_id:
                stop = start + cfg.image_seq_length
                identity = (ProjectedInput.image(pixels[image], shape).identity
                            if staged is None else staged[image])
                blocks.append(PrefixBlock(stop, identity, "image", pixels[image:image + 1]))
                image += 1
            else:
                stop = start + 1
                limit = min(len(values), start + block_size)
                while stop < limit and values[stop] != cfg.image_token_id:
                    stop += 1
                blocks.append(PrefixBlock(stop, block_identity(values[start:stop])))
            start = stop
        rows.append(PrefixRow(ids[index, -len(values):], tuple(blocks)))
    return rows, physical


def grouped_inputs(model, rows, counts, width, store, namespace):
    """Right-pad only the missing queries and deduplicate crops across rows.

    Past tokens end at the same column for every request. Left padding
    elsewhere belongs to the packed history and must never separate the
    last cached key from the first query in a local window.
    """
    pad = model.config.text_config.pad_token_id
    if pad is None:
        pad = int(model.config.image_token_id == 0)
    ids = rows[0].ids.new_full((len(rows), width), pad)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    images = []
    for index, (row, count) in enumerate(zip(rows, counts, strict=True)):
        offset = row.blocks[count - 1].stop if count else 0
        suffix = row.ids[offset:]
        ids[index, :len(suffix)].copy_(suffix)
        valid[index, :len(suffix)] = True
        for block in row.blocks[count:]:
            if block.kind == "image":
                images.append(ProjectedInput(block.pixels[0], tuple(block.pixels.shape[1:]), block.identity))
    inputs = {"input_ids": ids, "attention_mask": valid}
    if images:
        inputs["projected"] = _project(model, store, namespace, images)
    return inputs


def _project(model, store, namespace, crops):
    """Encode each unique crop miss once, preserving its original occurrence order."""
    def encode(items):
        values = model.get_image_features(torch.stack([item.pixels for item in items]))
        return values.flatten(1, 2).unbind(0)

    values = store.project(namespace, crops, encode)
    return _ProjectedCrops(values, model_revision(model.model))


def resolve_suffix(model, row, matched, store, namespace):
    """Reuse projected crops even when their preceding text or image order changes."""
    start = row.blocks[matched - 1].stop if matched else 0
    inputs = {"input_ids": row.ids[None, start:]}
    crops = [
        ProjectedInput(block.pixels[0], tuple(block.pixels.shape[1:]), block.identity)
        for block in row.blocks[matched:] if block.kind == "image"
    ]
    if crops:
        inputs["projected"] = _project(model, store, namespace, crops)
    return inputs


def scatter_projected(model, input_ids, projected):
    """Validate feature provenance and cardinality before updating embeddings."""
    if not isinstance(projected, _ProjectedCrops) or projected.revision != model_revision(model):
        raise ValueError("Foreign or stale projected crops")
    markers = input_ids.eq(model.config.image_token_id)
    states = model.embedding(input_ids)
    values = projected.values
    if (values.ndim != 2 or values.size(1) != states.size(-1) or values.device != states.device
            or values.size(0) != markers.sum()):
        raise ValueError("Projected crops do not match the planned suffix")
    return states.masked_scatter(markers[..., None], values.to(states.dtype))


def compact_history(config, cache):
    """Release any packed backing allocation when at least one layer evicts keys."""
    sizes = config.retained_tokens(cache.length)
    if all(layer["key"].size(2) == size and layer["value"].size(2) == size
           for layer, size in zip(cache.layers, sizes, strict=True)):
        return cache
    layers = []
    for layer, size in zip(cache.layers, sizes, strict=True):
        start = cache.length - size
        # Clone the global layers as well. Otherwise a packed global slice
        # would pin every local layer of the same original allocation.
        layers.append({name: value[:, :, start:].clone() for name, value in layer.items()})
    return DecoderCache(cache.owner, cache.length, cache.batch_size, tuple(layers))
