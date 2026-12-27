"""Extend a single unpadded image prompt over immutable KV pages.

The native family planner decides where a request can resume. The decoder
uses physical distances for masking and the per-request rotary cursor for
positions. Neither the page size nor the image grid defines both distances.

References
----------
https://docs.flashinfer.ai/api/attention.html
https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models
https://arxiv.org/abs/2511.21631
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SuffixKV:
    """Newly computed planes only, in layer-major K, V order.

    start refers to the physical token immediately after the match. It
    can be inside a page. That page is already owned by the index and
    must never be overwritten, even when its last tokens were recomputed.
    """

    start: int
    planes: tuple[Tensor, ...]

    def writable(self, pages, missing, length, page_size):
        """Map the writable tail to the page-aligned scatter interface."""
        first = (self.start + page_size - 1) // page_size
        last = (length + page_size - 1) // page_size
        if not missing or missing[0] < first or missing[-1] >= last:
            raise RuntimeError("A direct suffix cannot rewrite its borrowed prefix")
        offset = first * page_size - self.start
        width = length - first * page_size
        targets = [-1] * (last - first)
        for i in missing:
            targets[i - first] = pages[i]
        planes = tuple(x[:, :, offset:] for x in self.planes)
        return planes, (width,), (tuple(targets),)


@dataclass(frozen=True, slots=True)
class _Inputs:
    """Unpadded states, logical positions, next coordinate and DeepStack residuals."""

    states: Tensor
    positions: Tensor
    cursor: int
    injections: tuple = ()


def _qwen_media(model, ids, valid, pixels, grid, origin, features=None):
    """Translate native M-RoPE coordinates without shifting visual grid axes apart.

    A Qwen3 visual projection also carries residuals that must be applied
    *after* the corresponding decoder layers. The stored KV for each layer
    reflects exactly the earlier injections.
    """
    config = model.config
    qwen3 = config.model_type == "qwen3_vl"
    if qwen3:
        from ..models.vision_language.qwen3_vl.position import multimodal_positions, read_grid

        images = read_grid(grid, config.vision_config.spatial_merge_size, image=True)
        positions, cursor = multimodal_positions(config, ids, valid, images, ())
    else:
        from ..models.vision_language.qwen2_5_vl.position import positions_and_cursor

        positions, cursor = positions_and_cursor(config, ids, valid, grid, None, None, None)
    if features is None:
        features = model.model.visual(pixels, grid)
    states = model.embedding(ids)
    slots = ids.eq(config.image_token_id).flatten().nonzero(as_tuple=True)[0]
    projected = features.embeddings if qwen3 else features
    if projected.shape != (slots.numel(), states.size(-1)):
        raise ValueError("Vision grid and projected suffix slots disagree")
    states = states.flatten(0, 1).index_copy(0, slots, projected.to(states.dtype)).view_as(states)
    injections = ((slots, features.residuals),) if qwen3 else ()
    return _Inputs(states, positions + origin, int(cursor[0]) + origin, injections)


def _ordinary_media(model, inputs, valid):
    """Apply the family's projection to complete new image spans only.

    The source is the already validated native suffix, never a free-form
    collection of user-supplied embeddings. AnyRes may produce different
    numbers of features for successive images.
    """
    family = model.config.model_type
    ids, pixels = inputs["input_ids"], inputs.get("pixel_values")
    features = inputs.get("image_hidden_states")
    if family in ("mistral3", "ministral3_vl"):
        return model.model._fuse(ids, valid, pixels, inputs["image_sizes"], features, None)[0]
    if family == "internvl":
        return model.model._fuse(ids, valid, pixels, features)[0]
    if family == "llama4":
        features = inputs.get("projected_image_features")
        markers = model.validate_media(ids, valid, pixels, features)
        if features is None:
            features = model.get_projected_image_features(pixels)
    elif family in ("idefics3", "smolvlm"):
        markers = ids.eq(model.config.image_token_id)
        if features is None:
            features = model.get_image_features(pixels, inputs.get("pixel_attention_mask"))
    elif family == "llava_next":
        if features is None:
            features = torch.cat(model.get_image_features(pixels, inputs["image_sizes"]))
        markers = model.model.validate_media(ids, valid, None, features)
    elif family == "llava":
        markers = model.model.validate_media(ids, valid, pixels, features)
        if features is None:
            features = model.get_image_features(pixels)
    else:
        raise ValueError(f"No direct image suffix adapter for {family!r}")
    states = model.embedding(ids)
    if features.numel() != int(markers.sum()) * states.size(-1):
        raise ValueError("Projected suffix does not match the number of image slots")
    return states.masked_scatter(markers[..., None], features.to(states.dtype))


def _prepare(model, inputs, origin, length):
    ids = inputs["input_ids"]
    if (ids.shape != (1, length) or ids.dtype != torch.long
            or ids.device != model.embedding.weight.device):
        raise ValueError("Direct suffix requires compact IDs on the model device")
    if inputs.keys() & {"pixel_values", "image_features", "projected_image_features", "image_hidden_states"}:
        valid = torch.ones_like(ids, dtype=torch.bool)
        if model.config.model_type in ("qwen3_vl", "qwen2_5_vl"):
            return _qwen_media(model, ids, valid, inputs.get("pixel_values"), inputs["image_grid_thw"],
                               origin, inputs.get("image_features"))
        states = _ordinary_media(model, inputs, valid)
    else:
        states = model.embedding(ids)
    positions = torch.arange(origin, origin + length, dtype=torch.long, device=ids.device)[None]
    return _Inputs(states, positions, origin + length)


def run_layers(model, decoder, states, positions, physical, table, *, retain=False, injections=()):
    """Execute the same projections and feed-forward blocks for reads and appends.

    A single-token append stages KV inside PagedStep. A multi-token
    extension reads its local history from projections and retains them
    until the scheduler can reserve all missing pages atomically.
    """
    llama4 = model.config.model_type == "llama4"
    if hasattr(model, "_branch_phases"):
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(3, -1, -1)
        phases = model._branch_phases(positions, decoder.config, states.dtype)
    else:
        phases = decoder.rotary_emb(positions, states.dtype)
    planes = []
    for i, block in enumerate(decoder.layers):
        attn = block.self_attn
        normalized = block.input_layernorm(states)
        if llama4:
            projected = attn.project_step(normalized, phases, physical)
            q, k, v = (x.transpose(1, 2) for x in projected)
            context = table.attend(i, q, k, v, scale=attn.head_dim ** -0.5, chunk=attn.chunk)
        else:
            q, k, v = attn.project(normalized, phases)
            context = table.attend(i, q, k, v, scale=attn.scaling, window=attn.window)
        if retain:
            planes.extend((k, v))
        states = states + attn.o_proj(context.transpose(1, 2).flatten(2))
        normalized = block.post_attention_layernorm(states)
        if llama4:
            update = block.feed_forward(normalized)
            if block.is_moe_layer:
                update = update[0]
        else:
            update = block.mlp(normalized)
        states = states + update
        for slots, residuals in injections:
            if i < len(residuals):
                states = states.flatten(0, 1).index_add(0, slots, residuals[i].to(states.dtype)).view_as(states)
    return states, tuple(planes)


@torch.inference_mode()
def extend_prompt(model, decoder, inputs, storage, page_size, pages, start, cursor, layout, backend):
    """Evaluate only the unmatched tokens and project only the final hidden state."""
    from ..kernels.paged_extend import PagedExtend

    if not 0 < start < layout.length or model.training:
        raise ValueError("Expected a partial hit on a model in evaluation mode")
    table = PagedExtend(storage, page_size, (start,), (pages,), backend=backend)
    suffix = _prepare(model, inputs, cursor, layout.length - start)
    physical = None
    if model.config.model_type == "llama4":
        physical = torch.arange(start, layout.length, device=storage.device)[None]
    states, planes = run_layers(
        model, decoder, suffix.states, suffix.positions, physical, table,
        retain=True, injections=suffix.injections,
    )
    logits = model.lm_head(decoder.norm(states[:, -1:])[:, 0])
    return SuffixKV(start, planes), boundary_cursors(suffix, layout, start, cursor), logits


def boundary_cursors(suffix, layout, start, cursor):
    """Resolve native cache coordinates before translating any packed offsets."""
    ends = [n for n in layout.stops if start < n < layout.length]
    if suffix.positions.ndim == 3:
        # Each planned boundary is at a complete image or text block.
        # The next slot may start a fresh image. The maximum over the
        # preceding visual coordinates fixes the next diagonal position.
        local = suffix.positions[:, 0].amax(0).cummax(0).values
        values = (local[[n - start - 1 for n in ends]] + 1).tolist() if ends else []
        cursors = dict(zip(ends, values, strict=True))
    else:
        cursors = {n: cursor + n - start for n in ends}
    cursors[layout.length] = suffix.cursor
    return cursors
