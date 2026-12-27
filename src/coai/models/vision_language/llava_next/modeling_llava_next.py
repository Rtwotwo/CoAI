"""LLaVA-NeXT AnyRes feature packing and native Vicuna generation.

https://llava-vl.github.io/blog/2024-01-30-llava-next/
https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

import torch
from torch import Tensor, nn

from ....modeling_utils import PreTrainedModel
from ..llava import LlavaForConditionalGeneration, LlavaModel
from ..llava.modeling_llava import _visibility
from . import prefix_llava_next
from .anyres import ImageLayout, batch_layouts, validate_spans
from .configuration_llava_next import LlavaNextConfig
from .tile_projection import TileLimits, project_anyres


def merge_features(tiles: Tensor, layout: ImageLayout, newline: Tensor) -> Tensor:
    """Reassemble tile-local patches into a raster, crop it and terminate every row."""
    rows, cols, p = layout.rows, layout.columns, layout.patches
    if tiles.shape != (layout.tiles, p * p, newline.numel()):
        raise ValueError("Projected tiles do not match the CLIP feature grid")
    detail = tiles[1:].reshape(rows, cols, p, p, -1)
    raster = detail.permute(0, 2, 1, 3, 4).reshape(rows * p, cols * p, -1)
    top, left = layout.top, layout.left
    visible = raster[top:rows * p - top, left:cols * p - left]
    ends = newline.to(visible).expand(visible.size(0), 1, -1)
    local = torch.cat((visible, ends), dim=1).flatten(0, 1)
    return torch.cat((tiles[0], local), dim=0)


class LlavaNextModel(LlavaModel):
    """Use the LLaVA CLIP encoder and Llama cache with variable-length image spans."""

    config_class = LlavaNextConfig

    def __init__(self, config: LlavaNextConfig):
        super().__init__(config)
        dim = config.text_config.hidden_size
        self.image_newline = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.image_newline, std=dim ** -0.5)

    def tile_groups(self, pixels, layouts, *, device=None):
        """Accept flat tiles or a padded tile axis. Never send padding through CLIP."""
        if not isinstance(pixels, Tensor):
            raise ValueError("Expected pixel_values with CLIP tiles")
        counts = [layout.tiles for layout in layouts]
        if pixels.ndim == 4:
            self._check_pixels(pixels, device=device)
            if len(pixels) != sum(counts):
                raise ValueError("Packed tile count disagrees with image_sizes")
            return pixels.split(counts, dim=0)
        if pixels.ndim != 5 or len(pixels) != len(counts) or pixels.size(1) < max(counts):
            raise ValueError("Expected enough tiles per image in [images, tiles, channels, side, side]")
        self._check_pixels(pixels[0], device=device)
        return tuple(group[:count] for group, count in zip(pixels, counts))

    def project_tiles(self, pixels: Tensor) -> Tensor:
        """Project independent overview and detail views before spatial merging.

        CLIP positions and attention reset inside every view. The text
        projector operates on individual patches. No feature can depend
        on a tile's neighbours, its canvas location or the original image
        aspect ratio until merge_features arranges this output.
        """
        return super().get_image_features(pixels)

    def merge_tiles(self, projected: Tensor, layouts):
        """Apply the current image geometry even if all input tiles were reused."""
        blocks = projected.split([layout.tiles for layout in layouts], dim=0)
        return [merge_features(tiles, layout, self.image_newline)
                for tiles, layout in zip(blocks, layouts, strict=True)]

    def _encode(self, pixels, layouts, *, max_tiles_per_call=None):
        if max_tiles_per_call is not None:
            limits = TileLimits(max_tiles_per_call)
            # A CPU source may stay host-resident until its own call. Preserve
            # the original device contract when no limit was requested.
            host = isinstance(pixels, Tensor) and pixels.device.type == "cpu"
            groups = self.tile_groups(pixels, layouts, device=torch.device("cpu") if host else None)
            return project_anyres(self, groups, layouts, limits)
        groups = self.tile_groups(pixels, layouts)
        flat = pixels if pixels.ndim == 4 else torch.cat(groups, dim=0)
        return self.merge_tiles(self.project_tiles(flat), layouts)

    def get_image_features(self, pixel_values, image_sizes, *, max_tiles_per_call=None):
        """Return one [packed tokens, text width] matrix per image in occurrence order.

        Set max_tiles_per_call to a positive integer to project at most
        that many real CLIP views at a time. The overview counts as one
        view. The input may be flat or padded and may stay on CPU when
        using the bounded path. The default uses the one-call native merge.
        """
        return self._encode(pixel_values, batch_layouts(self.config, image_sizes),
                            max_tiles_per_call=max_tiles_per_call)

    def validate_media(self, ids, valid, pixels, features):
        """Validate the packed input at the inherited Llama scatter boundary."""
        markers = ids == self.config.image_token_id
        if pixels is not None or (markers & ~valid).any():
            raise ValueError("Only visible, projected AnyRes spans can be fused")
        if markers.sum() != (0 if features is None else len(features)):
            raise ValueError("Image markers require complete projected image features")
        return markers

    def inspect(self, input_ids, pixel_values=None, *, image_sizes=None, image_hidden_states=None,
                attention_mask=None, past_key_values=None, max_tiles_per_call=None,
                _planned_suffix=False, **options):
        """Unpack geometry before delegating positions, visibility and KV to the text path."""
        if max_tiles_per_call is not None and pixel_values is None:
            raise ValueError("max_tiles_per_call requires pixel_values")
        features = image_hidden_states
        if pixel_values is not None or features is not None or image_sizes is not None:
            if past_key_values is not None and not _planned_suffix:
                raise ValueError("Cached decoding accepts text only")
            if (pixel_values is None) == (features is None):
                raise ValueError("Supply image_sizes with either pixels or projected features")
            layouts = batch_layouts(self.config, image_sizes)
            if input_ids.ndim != 2 or not input_ids.numel():
                raise ValueError("Expected nonempty input_ids [batch, time]")
            valid = _visibility(input_ids, attention_mask, past_key_values)
            validate_spans(input_ids, valid, self.config.image_token_id, layouts)
            if pixel_values is not None:
                features = self._encode(pixel_values, layouts, max_tiles_per_call=max_tiles_per_call)
            dim = self.config.text_config.hidden_size
            if isinstance(features, (tuple, list)):
                if len(features) != len(layouts) or any(
                    not isinstance(x, Tensor) or x.shape != (layout.tokens, dim)
                    for x, layout in zip(features, layouts)
                ):
                    raise ValueError("Projected image blocks disagree with image_sizes")
                features = torch.cat(features)
            if (not isinstance(features, Tensor) or features.shape != (sum(x.tokens for x in layouts), dim)
                    or not features.is_floating_point() or features.device != self.embedding.weight.device):
                raise ValueError("Expected packed floating-point image features on the model device")
            features = features.to(self.embedding.weight.dtype)
        return super().inspect(
            input_ids, attention_mask=attention_mask, past_key_values=past_key_values,
            image_hidden_states=features, _planned_suffix=_planned_suffix, **options,
        )


class LlavaNextForConditionalGeneration(LlavaForConditionalGeneration):
    """Generate text after an AnyRes prompt with branchable, request-local KV."""

    config_class = LlavaNextConfig

    def __init__(self, config: LlavaNextConfig):
        # Build the NeXT backbone directly so even full-size configs allocate only one tower pair.
        PreTrainedModel.__init__(self, config)
        self.model = LlavaNextModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Normalize the v1.6 newline key alongside the inherited legacy tower aliases."""
        if "image_newline" in weights:
            if "model.image_newline" in weights:
                raise ValueError("Duplicate image newline weights")
            weights = dict(weights)
            weights["model.image_newline"] = weights.pop("image_newline")
        return super().from_state_dict(config, weights, device=device)

    def get_image_features(self, pixel_values, image_sizes, *, max_tiles_per_call=None):
        """Project AnyRes images with an optional hard limit on views per CLIP call."""
        return self.model.get_image_features(pixel_values, image_sizes, max_tiles_per_call=max_tiles_per_call)

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_llava_next.plan_prefix(
            self.model, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt, block_size):
        return prefix_llava_next.plan_prefix(self.model, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        return prefix_llava_next.cached_suffix(self.model, row, matched, features, namespace)

    def cached_bounded_suffix(self, row, matched, features, tiles, namespace, max_tiles_per_call):
        """Apply the view ceiling after both optional projection cache lookups."""
        return prefix_llava_next.cached_tile_suffix(
            self.model, row, matched, features, tiles, namespace, max_tiles_per_call=max_tiles_per_call,
        )

    def plan_tiled_prefix(self, prompt, block_size):
        """Fingerprint each real input view when independent tile caching is enabled."""
        return prefix_llava_next.plan_prefix(self.model, prompt, block_size, index_tiles=True)

    def cached_tile_suffix(self, row, matched, features, tiles, namespace):
        """Resolve independent projections before the decoder sees the suffix."""
        return prefix_llava_next.cached_tile_suffix(self.model, row, matched, features, tiles, namespace)
