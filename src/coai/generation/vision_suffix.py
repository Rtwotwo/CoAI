"""Batch and reuse independent vision projections for paged image decoders.

References
----------
https://docs.vllm.ai/en/latest/design/mm_processing/
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models
https://arxiv.org/abs/2511.21631

Native prefix planners already validate complete image spans. Keep their
content identities and geometry on the host, but no references to queue
tensors, CUDA canvases or hidden states in the shared KV index. A later
lookup can skip both the tower and device transfer of a matched image.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .prefill_inputs import _MASKED, _PIXTRAL, _QWEN, _pack_pixels, validate_host_tokens
from .prefix.plan import PrefixBlock, PrefixRow, block_identity
from .prefix.batch import needs_row_forward
from .prefix.features import FeatureCacheInfo, ProjectedInput, ProjectionStore
from .vision_budget import AnyResWorkInfo, VisionBudget, VisionCall, VisionWorkInfo


@dataclass(frozen=True, slots=True)
class ImageSpan:
    """Host-only address of a complete, independently projectable input.

    start and stop are physical prompt columns. offset and count index
    processed pixels in the singleton CPU prompt. One unit is an image for
    most families and a native tile for InternVL and Llama 4.
    """

    start: int
    stop: int
    offset: int
    count: int
    grid: tuple[int, ...]
    identity: bytes
    tokens: int


def image_spans(config, row) -> tuple[ImageSpan, ...]:
    """Separate the visual content key from the position-sensitive KV key."""
    spans = []
    family = config.model_type
    start = offset = 0
    for block in row.blocks:
        if block.kind == "text":
            start = block.stop
            continue
        if block.kind != "image":
            raise ValueError("Only complete image spans are supported by the image scheduler")
        if family in ("llama4", "qwen3_vl"):
            projection = block.projection
        elif family == "qwen2_5_vl":
            projection, = block.groups
        elif family in _MASKED or family in _PIXTRAL or family == "llava_next":
            projection = row.images[len(spans)]
        elif family in ("llava", "internvl"):
            projection = ProjectedInput(block.pixels, (), block.identity)
        else:
            raise ValueError(f"Missing image projection adapter for {family!r}")

        count = 1
        grid = projection.grid
        tokens = block.stop - start
        if family in _QWEN:
            count = projection.pixels.size(0)
            tokens = count // config.vision_config.spatial_merge_size ** 2
        elif family in _PIXTRAL:
            height, width = grid
            tokens = (height // config.image_stride) * (width // config.image_stride)
        elif family == "llava_next":
            count = len(projection.pixels)
        spans.append(ImageSpan(start, block.stop, offset, count, grid, projection.identity, tokens))
        offset += count if family in _QWEN else 1
        start = block.stop
    return tuple(spans)


@dataclass(frozen=True)
class VisionInfo(FeatureCacheInfo):
    """Image-level reuse and physical calls, separate from language KV pages.

    batches counts tower calls for unique misses, including singletons.
    peak_batch_images is the largest number of independent inputs per call.
    Tensor bytes include all retained DeepStack levels and exclude scratch.
    """

    batches: int
    peak_batch_images: int


@dataclass(frozen=True)
class _Source(ProjectedInput):
    """Short-lived view of a validated CPU request. Only misses are staged."""

    tokens: int
    mask: Tensor | None = None


class SharedImagePrompt(dict):
    """Private text tensors and read-only views of registered image units.

    Only the host-planned vision path consumes this representation. Each
    view addresses its original singleton, never a padded batch canvas.
    The tower receives a newly packed batch from _encode on a cache miss.
    Keys by physical start keep repeated images and moved tiles distinct.
    """

    __slots__ = ("sources", "pixel_dtype", "decoder_keys")

    def __init__(self, family, prompt, sources):
        super().__init__(input_ids=prompt["input_ids"], attention_mask=prompt["attention_mask"])
        self.pixel_dtype = sources[0][1].prompt["pixel_values"].dtype
        self.decoder_keys = tuple(key for _, record in sources for key in record.decoder_keys)
        self.sources = {
            start + span.start: _source(family, record.prompt, span)
            for start, record in sources for span in record.spans
        }


def _source(family, prompt, item):
    if isinstance(prompt, SharedImagePrompt):
        source = prompt.sources[item.start]
        if (source.identity != item.identity or source.grid != item.grid
                or source.tokens != item.tokens or source.pixels.dtype != prompt.pixel_dtype):
            raise ValueError("Queued image view disagrees with the validated prefix")
        return source
    pixels = prompt["pixel_values"]
    i = item.offset
    mask = None
    if family in _MASKED:
        data = pixels[0, i]
        mask = prompt["pixel_attention_mask"][0, i]
    elif family in _PIXTRAL:
        h, w = item.grid
        data = pixels[i, :, :h, :w]
    elif family == "llava_next":
        data = pixels[i, :item.count]
    else:
        data = pixels[i:i + item.count]
    return _Source(data, item.grid, item.identity, item.tokens, mask)


def registered_prefix(config, prompt: SharedImagePrompt, images: tuple[ImageSpan, ...], size: int):
    """Compose a native page plan without assembling a media tensor.

    Each image was parsed and frozen at registration. The interleaved
    text was checked by the same processor, excluding media control IDs.
    These families have no row-level prompt rewrites. Consequently every
    visual span is unchanged except for its start, stop and pixel offset.
    Text between successive spans must be segmented afresh, including
    any native separators or wrappers that lie outside a tile.

    This row is for _layout only. It has no payload for PrefixRow.suffix.
    Misses gather actual pixels through the vision batcher's source map.
    """
    family = config.model_type
    if family not in (*_MASKED, *_PIXTRAL, *_QWEN, "llava", "llava_next", "llama4", "internvl"):
        raise ValueError("No registered page composition rule for this family")
    ids = validate_host_tokens(config, prompt)[0]
    tokens = ids.tolist()
    if not images or len(images) != len(prompt.sources) or len(images) != len(prompt.decoder_keys):
        raise ValueError("Expected one native decoder key and projection per image span")
    if tokens.count(config.image_token_id) != sum(span.tokens for span in images):
        raise ValueError("Image token count disagrees with registered media")

    physical = family == "llama4"
    if physical:
        from ..models.vision_language.llama4_vl.prefix_llama4_vl import tile_identity

    blocks = []
    cursor = offset = 0

    def add_text(first, end):
        for start in range(first, end, size):
            stop = min(start + size, end)
            columns = tuple(range(start, stop)) if physical else ()
            blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop], grid=columns)))

    for span, key in zip(images, prompt.decoder_keys, strict=True):
        if (not cursor <= span.start < span.stop <= len(tokens) or span.offset != offset
                or span.start not in prompt.sources or span.count < 1
                or tokens[span.start:span.stop].count(config.image_token_id) != span.tokens):
            raise ValueError("Invalid registered image boundaries or pixel offsets")
        source = _source(family, prompt, span)
        if family in _QWEN or family == "llava_next":
            if len(source.pixels) != span.count:
                raise ValueError("Registered patch or tile count changed")
        elif span.count != 1:
            raise ValueError("Expected a single registered visual unit")
        add_text(cursor, span.start)
        if physical:
            key = tile_identity(source.identity, range(span.start, span.stop))
        blocks.append(PrefixBlock(span.stop, key, "image"))
        cursor = span.stop
        offset += span.count if family in _QWEN else 1
    add_text(cursor, len(tokens))
    return PrefixRow(ids, tuple(blocks))


def host_suffix(config, prompt, layout, start, device):
    """Stage only the unprocessed raw inputs of a validated host plan.

    The queue owns an unpadded singleton. Native block boundaries let us
    skip both a second round of content hashing and the original pixels
    of KV hits. Preserve each family's native suffix format, including
    the full physical mask required by Llama 4's restored prefix path.
    """
    if not 0 < start < layout.length or start not in layout.stops:
        raise ValueError("Expected a complete native prefix boundary")
    family = config.model_type
    inputs = {"input_ids": prompt["input_ids"][:, start:]}
    if family == "llama4":
        inputs["attention_mask"] = prompt["attention_mask"]
    if start < layout.media_end:
        spans = [s for s in layout.images if s.stop > start]
        if not spans or spans[0].start < start:
            raise ValueError("Unmatched media must start at a complete image boundary")
        pixels = prompt["pixel_values"]
        offset = spans[0].offset
        if family in _MASKED:
            inputs["pixel_values"] = pixels[:, offset:]
            inputs["pixel_attention_mask"] = prompt["pixel_attention_mask"][:, offset:]
        elif family in _QWEN:
            # Patch offsets count unmerged patches. Grid offsets count images.
            inputs["pixel_values"] = pixels[offset:]
            inputs["image_grid_thw"] = prompt["image_grid_thw"][-len(spans):]
        elif family in _PIXTRAL:
            from ..models.vision_language.mistral3.processing_mistral3 import pack_images

            inputs.update(pack_images([_source(family, prompt, s).pixels for s in spans]))
        elif family == "llava_next":
            # AnyRes crop-axis padding is not a tower input.
            groups = [pixels[s.offset, :s.count] for s in spans]
            inputs["pixel_values"] = groups[0] if len(groups) == 1 else torch.cat(groups)
            inputs["image_sizes"] = prompt["image_sizes"][offset:]
        else:
            inputs["pixel_values"] = pixels[offset:]
    return {key: value.to(device=device) for key, value in inputs.items()}


def _levels(config):
    if config.model_type == "qwen3_vl":
        return 1 + len(config.vision_config.deepstack_visual_indexes)
    return 1


def _encode(model, items):
    """Run the native tower with exactly the selected images, masks and grids."""
    family = model.config.model_type
    device = model.embedding.weight.device
    pixels = [item.pixels for item in items]
    if family in _MASKED:
        values = torch.stack(pixels)[None].to(device=device)
        mask = torch.stack([item.mask for item in items])[None].to(device=device)
        return model.get_image_features(values, mask).unbind(0)
    if family in _PIXTRAL:
        # Allocate the final canvas once. Padding every image separately
        # before stacking would keep a second full batch alive on the host.
        values = _pack_pixels([p[None] for p in pixels]).to(device=device)
        sizes = torch.tensor([item.grid for item in items], dtype=torch.long, device="cpu")
        return model.get_image_features(pixel_values=values, image_sizes=sizes)
    values = torch.cat(pixels, dim=0).to(device=device)
    if family in _QWEN:
        grid = torch.tensor([item.grid for item in items], dtype=torch.long, device="cpu")
        features = model.model.visual(values, grid)
        levels = _levels(model.config)
        if family == "qwen3_vl":
            # Store a token and all its taps in the same allocation. A
            # cache hit never reconstructs a tap from a later hidden state.
            features = torch.stack((features.embeddings, *features.residuals), 1).flatten(0, 1)
        return features.split([item.tokens * levels for item in items])
    if family == "llava_next":
        sizes = torch.tensor([item.grid for item in items], dtype=torch.long, device="cpu")
        return model.get_image_features(values, sizes)
    if family == "llama4":
        return model.get_projected_image_features(values).unbind(0)
    return model.get_image_features(values).unbind(0)


def _attach(config, inputs, spans, parts):
    """Restore occurrence order before native fusion and rotary indexing."""
    if not spans:
        return
    family = config.model_type
    # Even a single occurrence gets a private output. A decoder operation
    # must never gain a mutable alias to a retained projection.
    matrix = torch.cat(parts, dim=0)
    if family in _QWEN:
        inputs["image_grid_thw"] = torch.tensor([s.grid for s in spans], dtype=torch.long, device="cpu")
        if family == "qwen3_vl":
            from ..models.vision_language.qwen3_vl.vision import VisualFeatures

            base, *taps = matrix.unflatten(0, (-1, _levels(config))).unbind(1)
            inputs["image_features"] = VisualFeatures(base, tuple(taps))
        else:
            inputs["image_features"] = matrix
    elif family in _PIXTRAL or family == "llava_next":
        sizes = [s.grid for s in spans]
        inputs["image_sizes"] = (torch.tensor(sizes, device="cpu", dtype=torch.long)
                                 if family == "llava_next" else sizes)
        inputs["image_hidden_states"] = matrix
    else:
        key = "projected_image_features" if family == "llama4" else "image_hidden_states"
        inputs[key] = matrix.unflatten(0, (len(spans), -1))


class VisionBatch:
    """Resolve all independent vision inputs for one shared arena.

    The owner serializes calls, verifies the model revision and binds one
    device and stream. Valid projections may outlive a failed language
    forward, since they do not include text, position or decoder state.
    """

    def __init__(self, max_images, max_bytes, namespace_bytes, batch_bytes=None, batch_patches=None,
                 batch_tiles=None):
        self._budget = VisionBudget(max_images, batch_bytes, batch_patches)
        self.tile_limits = None
        if batch_tiles is not None:
            from ..models.vision_language.llava_next.tile_projection import TileLimits

            self.tile_limits = TileLimits(batch_tiles, max_images, batch_bytes, batch_patches)
        self.tile_work = AnyResWorkInfo()
        self._store = ProjectionStore(max_bytes, namespace_bytes, label="max_namespace_vision_bytes")
        self.work = VisionWorkInfo()

    def info(self):
        return VisionInfo(**vars(self._store.info()), batches=self.work.batches,
                          peak_batch_images=self.work.peak_images)

    def clear(self, namespace):
        self._store.clear(namespace)

    def validate(self, config, prompt, layout):
        """Reject impossible misses before a request can block the FIFO."""
        if self._budget.bounded:
            for i, span in enumerate(layout.images):
                source = _source(config.model_type, prompt, span)
                if self.tile_limits is None:
                    self._budget.check(config, source, i)
                else:
                    vision = config.vision_config
                    self.tile_limits.capacity(source.pixels[0].nbytes,
                                              (vision.image_size // vision.patch_size) ** 2)

    def _record_tiles(self, call):
        """Retain physical work on retry without publishing incomplete images."""
        images = tuple(r.image for r in call.parts)
        work = VisionCall(images, call.input_bytes, call.patches, 0, 0)
        self.work = self.work.record(work, completed=call.completed)
        self.tile_work = self.tile_work.record(call)

    def _tile_misses(self, model, items):
        """Reassemble actual views directly into complete feature cache entries."""
        from ..models.vision_language.llava_next.anyres import image_layout
        from ..models.vision_language.llava_next.tile_projection import project_anyres

        layouts = [image_layout(model.config, *item.grid) for item in items]
        if any(layout.tokens != item.tokens for layout, item in zip(layouts, items, strict=True)):
            raise ValueError("AnyRes token count disagrees with the validated media layout")
        return project_anyres(model.model, [item.pixels for item in items], layouts,
                              self.tile_limits, on_call=self._record_tiles)

    def _whole_misses(self, model, items):
        """Group before staging. Scatter the results back to first-seen order."""
        calls = self._budget.plan(model.config, items, serial=needs_row_forward(model))
        levels = _levels(model.config)
        device = model.embedding.weight.device
        width = model.config.text_config.hidden_size
        results = [None] * len(items)
        for call in calls:
            values = _encode(model, [items[i] for i in call.indices])
            for i, value in zip(call.indices, values, strict=True):
                if (not isinstance(value, Tensor) or value.device != device or not value.is_floating_point()
                        or value.shape != (items[i].tokens * levels, width)):
                    raise ValueError("Vision projection disagrees with the validated media layout")
                results[i] = value
            self.work = self.work.record(call)
        return results

    def _misses(self, model, items):
        if self.tile_limits is not None:
            results = self._tile_misses(model, items)
        else:
            results = self._whole_misses(model, items)
        # Check the entire group before publishing its first entry. A
        # failed encoder must not poison subsequent requests. Keep this
        # to one device synchronization and skip it for stateless batches.
        if self._store.info().max_bytes and not torch.stack([x.isfinite().all() for x in results]).all():
            raise FloatingPointError("Cannot cache non-finite vision projections")
        return results

    @torch.inference_mode()
    def prepare(self, model, requests, *, cold=False):
        """Prepare either one right-padded cold batch or a list of unpadded edits.

        Each request is a tuple of CPU prompt, immutable layout and first
        unmatched token. Only rows from the same namespace can share work.
        """
        family = model.config.model_type
        device = model.embedding.weight.device
        namespace = requests[0][1].keys[0][0]
        groups, tokens = [], []
        for prompt, layout, start in requests:
            if layout.keys[0][0] != namespace:
                raise ValueError("An image projection batch cannot span namespaces")
            if not 0 <= start < layout.length or cold and start:
                raise ValueError("Expected a valid native suffix boundary")
            spans = tuple(item for item in layout.images if item.stop > start)
            if spans and spans[0].start < start:
                raise ValueError("A suffix cannot split an image unit")
            groups.append(spans)
            tokens.append(prompt["input_ids"][0, start:])

        sources = [_source(family, prompt, item)
                   for (prompt, _, _), spans in zip(requests, groups, strict=True) for item in spans]
        parts = self._store._resolve(namespace, sources, lambda x: self._misses(model, x)) if sources else ()
        if cold:
            pad = (model.config.text_config.pad_token_id if family in _QWEN else model.config.pad_token_id)
            ids = pad_sequence(tokens, batch_first=True, padding_value=pad or 0)
            masks = pad_sequence([p["attention_mask"][0] for p, _, _ in requests], batch_first=True)
            inputs = {"input_ids": ids.to(device=device), "attention_mask": masks.to(device=device)}
            _attach(model.config, inputs, [item for group in groups for item in group], parts)
            return inputs

        # The compact ID buffer travels to the model device once for all
        # suffixes. Per-request coordinate construction still sees its own IDs.
        packed = torch.cat(tokens).to(device=device)
        pieces = packed.split([x.numel() for x in tokens])
        outputs = []
        offset = 0
        for piece, spans in zip(pieces, groups, strict=True):
            inputs = {"input_ids": piece[None]}
            _attach(model.config, inputs, spans, parts[offset:offset + len(spans)])
            offset += len(spans)
            outputs.append(inputs)
        return outputs
