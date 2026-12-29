"""Position-aware, tile-granular prefix reuse for Llama 4.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

Projection keys describe independent tiles. Decoder keys additionally bind
the absolute physical columns. Dropping left padding changes the local
attention windows and can also change NoPE temperature at a scale boundary.
"""

from array import array
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from ....cache_utils import DecoderCache
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)
from ....generation.prefix.store import _restore_batch


@dataclass(frozen=True, kw_only=True)
class _TileBlock(PrefixBlock):
    """Keep the position-independent projection on the request's plan only."""

    projection: ProjectedInput


@dataclass(frozen=True)
class _PhysicalRow(PrefixRow):
    """Keep positions through planning only. The resident tree holds compact KV."""

    source: Tensor
    valid: Tensor
    columns: tuple[int, ...]

    def physical_suffix(self, matched):
        start = self.columns[self.blocks[matched - 1].stop - 1] + 1 if matched else 0
        end = self.columns[-1] + 1
        return dict(input_ids=self.source[:, start:end], attention_mask=self.valid[:, :end])

    def suffix(self, matched):
        inputs = self.physical_suffix(matched)
        tiles = [b.pixels for b in self.blocks[matched:] if b.kind == "image"]
        if tiles:
            inputs["pixel_values"] = torch.cat(tiles)
        return inputs


def tile_identity(content: bytes, columns) -> bytes:
    """Bind one tile projection to the decoder's physical token positions.

    Native batch planning passes the valid column subset, whereas a
    registered, unpadded prompt supplies a range at its relocated offset.
    """
    key = sha256(b"llama4_tile" + content)
    key.update(array("q", columns))
    return key.digest()


def plan_prefix(model, prompt, block_size, *, device=None, image_hints=None):
    """Create indivisible tile blocks and bounded text segments for every row."""
    if "input_ids" not in prompt or prompt.keys() - {"input_ids", "pixel_values", "attention_mask"}:
        raise ValueError("Only unlabelled Llama 4 processor prompts can be reused")
    if device is None:
        device = model.embedding.weight.device
    ids, valid, _, physical = prompt_metadata(prompt, device)
    cfg = model.config
    if ((ids < 0) | (ids >= cfg.vocab_size)).any():
        raise ValueError("Prompt token outside the vocabulary")
    pixels = prompt.get("pixel_values")
    model.validate_media(ids, valid, pixels, None, device=device)
    width = cfg.image_seq_length
    grid = (width,)
    rows = []
    tile = 0
    for i, row in enumerate(ids):
        columns = tuple(valid[i].nonzero(as_tuple=True)[0].tolist())
        tokens = row[valid[i]].tolist()
        blocks = []
        start = 0
        while start < len(tokens):
            if tokens[start] == cfg.image_token_id:
                end = start + width
                image = pixels[tile:tile + 1]
                content = prepared_identity(image_hints, start, end)
                projection = (ProjectedInput.image(image, grid) if content is None
                              else ProjectedInput(image, grid, content))
                key = tile_identity(projection.identity, columns[start:end])
                # Count one image on its overview. A bare patch run with
                # no processor separators is itself treated as one image.
                detail = end < len(tokens) and tokens[end] in (cfg.tile_x_separator_id, cfg.tile_y_separator_id)
                blocks.append(_TileBlock(
                    end, key, "image", pixels=image,
                    media_count=int(not detail), projection=projection,
                ))
                tile += 1
            else:
                end = start + 1
                while end < min(start + block_size, len(tokens)) and tokens[end] != cfg.image_token_id:
                    end += 1
                blocks.append(PrefixBlock(end, block_identity(tokens[start:end], grid=columns[start:end])))
            start = end
        source = prompt["input_ids"][i:i + 1]
        rows.append(_PhysicalRow(source[0, physical[i]], tuple(blocks), source, physical[i:i + 1], columns))
    return rows, physical


def cached_suffix(model, row, matched, features, namespace):
    """Project only the missing tiles regardless of text, padding and image placement."""
    inputs = row.physical_suffix(matched)
    tiles = [block.projection for block in row.blocks[matched:] if isinstance(block, _TileBlock)]
    if tiles and matched:
        # The reused image prefix needs no projection read. Retain its
        # projections ahead of obsolete siblings if new tiles compete
        # for the last entries in a session's feature budget.
        for block in row.blocks[:matched]:
            if isinstance(block, _TileBlock):
                features.touch(namespace, block.projection.identity)
    if tiles:
        def encode(missing):
            return model.get_projected_image_features(torch.cat([item.pixels for item in missing])).unbind()

        packed = features.project(namespace, tiles, encode)
        inputs["projected_image_features"] = packed.unflatten(0, (len(tiles), -1))
    return inputs


def prefill_suffix(model, inputs, cache):
    """Restore masked slots before computation and remove them before insertion."""
    full = inputs["attention_mask"]
    offset = full.size(1) - inputs["input_ids"].size(1)
    if cache is not None:
        cache = _restore_batch([cache], full[:, :offset])
    result = model.forward_features(**inputs, past_key_values=cache, use_cache=True, _planned_suffix=True)
    if full.all():
        return result
    indices = full[0].nonzero(as_tuple=True)[0]
    kv = result.past_key_values.kv
    layers = tuple({name: plane.index_select(2, indices) for name, plane in layer.items()} for layer in kv.layers)
    mask = full.new_ones((1, indices.numel()))
    snapshot = MultimodalCache(DecoderCache(kv.owner, indices.numel(), 1, layers), mask,
                               result.past_key_values.next_position)
    local = full[0, offset:].nonzero(as_tuple=True)[0]
    return result._replace(
        last_hidden_state=result.last_hidden_state.index_select(1, local),
        position_ids=result.position_ids.index_select(1, local),
        past_key_values=snapshot,
    )
