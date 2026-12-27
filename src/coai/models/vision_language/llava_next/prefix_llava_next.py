"""Atomic AnyRes spans for content-aware KV and projected feature reuse.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import dataclass

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)
from ....generation.prefix.profiling import measured, phase
from .anyres import batch_layouts, image_layout, validate_spans
from .tile_projection import TileLimits, merge_resolved_tiles, project_anyres


@dataclass(frozen=True)
class _IndexedImage(ProjectedInput):
    """Short-lived views and their identities for independent CLIP inputs."""

    tile_keys: tuple[bytes, ...]


@measured("tile_index")
def _index_image(tiles, layout):
    """Transfer a live tile group once, preserving the original image key.

    Both keys include dtype, shape and the exact bytes of processed pixels.
    The additional tile keys deliberately exclude position, canvas and
    source size. Those fields only affect the downstream merge operation.
    Each group excludes the unused tail of a padded batch. Host staging
    holds a single contiguous image group, including its overview.
    """
    host = tiles.detach().contiguous().cpu()
    key = block_identity([], kind="image", grid=layout.size + layout.canvas, pixels=host)
    keys = tuple(block_identity([], kind="clip_tile", pixels=tile) for tile in host)
    return _IndexedImage(tiles, layout.size, key, keys)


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


def plan_prefix(model, prompt, block_size, *, index_tiles=False, device=None, image_hints=None):
    """Validate the entire prompt before looking up even a complete cache hit."""
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_sizes"}
    if "input_ids" not in prompt or prompt.keys() - allowed:
        raise ValueError("Cache only unlabelled LLaVA-NeXT processor prompts")
    if device is None:
        device = model.embedding.weight.device
    ids, valid, _, physical = prompt_metadata(prompt, device)
    if ((ids < 0) | (ids >= model.config.vocab_size)).any():
        raise ValueError("Prompt ID outside the vocabulary")
    pixels, sizes = prompt.get("pixel_values"), prompt.get("image_sizes")
    if (pixels is None) != (sizes is None):
        raise ValueError("Prefix reuse needs both image_sizes and pixel_values")
    layouts = batch_layouts(model.config, sizes) if sizes is not None else ()
    marker = model.config.image_token_id
    validate_spans(ids, valid, marker, layouts)
    groups = model.tile_groups(pixels, layouts, device=device) if layouts else ()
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
                if index_tiles:
                    image = _index_image(tiles, layout)
                else:
                    key = prepared_identity(image_hints, start, stop)
                    if key is None:
                        key = block_identity([], kind="image", grid=layout.size + layout.canvas, pixels=tiles)
                    image = ProjectedInput(tiles, layout.size, key)
                images.append(image)
                blocks.append(PrefixBlock(stop, image.identity, "image", pixels=tiles))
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


def cached_tile_suffix(model, row, matched, features, tiles, namespace, *, max_tiles_per_call=None):
    """Reuse projections under image edits without reusing stale decoder state.

    The parent trie has already removed the fully matched causal prefix.
    An optional whole-image hit bypasses the finer index. Otherwise gather
    the unique tile misses from all suffix images before partitioning
    the CLIP calls. Restore tile order before applying the current crop.
    The same tensor can serve multiple tile locations, including the
    overview, because positional encoding is local to one CLIP view.
    """
    inputs, images = row.remaining(matched)
    if not images:
        return inputs

    def encode_tiles(missing):
        if max_tiles_per_call is None:
            pixels = torch.stack([item.pixels for item in missing])
            return model.project_tiles(pixels).unbind(dim=0)

        # The store publishes only after its callback succeeds. Validate
        # every projected tile before publishing any, including hidden
        # patches that may be visible under another crop on a future hit.
        result, finite = [], []
        shape = (model.config.image_seq_length, model.config.text_config.hidden_size)
        for start in range(0, len(missing), max_tiles_per_call):
            chunk = missing[start:start + max_tiles_per_call]
            pixels = torch.stack([item.pixels for item in chunk])
            projected = model.project_tiles(pixels)
            if (not isinstance(projected, torch.Tensor) or projected.device != pixels.device
                    or not projected.is_floating_point() or projected.shape != (len(chunk), *shape)):
                raise ValueError("Unexpected projected CLIP tile shape, dtype or device")
            result.extend(projected.unbind(0))
            finite.append(projected.isfinite().all())
        if not torch.stack(finite).all():
            raise FloatingPointError("Cannot cache non-finite CLIP tile projections")
        return result

    def assemble(missing_images):
        layouts = [image_layout(model.config, *image.grid) for image in missing_images]
        if tiles is None:
            # The same path supports KV-only and whole-image caches.
            # No tile hashing or full batch copy is needed in these modes.
            return project_anyres(model, [item.pixels for item in missing_images], layouts,
                                  TileLimits(max_tiles_per_call))
        requests = [
            ProjectedInput(tile, (), key)
            for image in missing_images
            for tile, key in zip(image.pixels.unbind(0), image.tile_keys, strict=True)
        ]
        if max_tiles_per_call is not None:
            # Borrow immutable tile matrices until the final raster copy.
            # Do not concatenate a full spatial batch just to split it again.
            views = tiles._resolve(namespace, requests, encode_tiles)
            with phase("tile_merge"):
                return merge_resolved_tiles(views, layouts, model.image_newline)
        flat = tiles.project(namespace, requests, encode_tiles)
        projected = flat.view(len(requests), -1, flat.size(-1))
        with phase("tile_merge"):
            return model.merge_tiles(projected, layouts)

    if features.info().max_bytes:
        def checked_assemble(missing_images):
            values = assemble(missing_images)
            if max_tiles_per_call is not None and not torch.stack([v.isfinite().all() for v in values]).all():
                raise FloatingPointError("Cannot cache non-finite AnyRes image features")
            return values

        merged = features.project(namespace, images, checked_assemble, phase_name="tile_lookup")
    else:
        merged = torch.cat(assemble(images))
    inputs["image_hidden_states"] = merged
    return inputs
