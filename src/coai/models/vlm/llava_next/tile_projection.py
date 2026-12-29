"""Project LLaVA-NeXT views in bounded calls and write the final sequence.

The overview is followed by a row-major grid of independent CLIP views.
Spatial unpadding is defined on the *global* patch grid. Cropping each
view by the same margin would silently delete interior patch rows.

References
----------
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor

from .anyres import ImageLayout


@dataclass(frozen=True, slots=True)
class TileRange:
    """A contiguous slice of one image's real views, including tile 0 if present."""

    image: int
    first: int
    stop: int
    total: int


@dataclass(frozen=True, slots=True)
class TileCall:
    """Host metadata for one CLIP invocation. No device tensor is retained."""

    parts: tuple[TileRange, ...]
    tiles: int
    input_bytes: int
    patches: int

    @property
    def completed(self):
        return sum(p.stop == p.total for p in self.parts)

    @property
    def split_images(self):
        return sum(p.stop == p.total and p.first > 0 for p in self.parts)


@dataclass(frozen=True, slots=True)
class TileLimits:
    """Independent limits on the physical payload of one native projection."""

    max_tiles: int
    max_images: int | None = None
    max_bytes: int | None = None
    max_patches: int | None = None

    def __post_init__(self):
        if type(self.max_tiles) is not int or self.max_tiles <= 0:
            raise ValueError("max_tiles_per_call must be a positive integer")
        for name in ("max_images", "max_bytes", "max_patches"):
            n = getattr(self, name)
            if n is not None and (type(n) is not int or n <= 0):
                raise ValueError(f"{name} must be a positive integer or None")

    def capacity(self, tile_bytes: int, tile_patches: int) -> int:
        """A single view is indivisible, even when only a few patches survive."""
        count = self.max_tiles
        if self.max_bytes is not None:
            if tile_bytes > self.max_bytes:
                raise BufferError(f"One CLIP tile needs {tile_bytes} bytes, "
                                  f"exceeding max_vision_batch_bytes={self.max_bytes}")
            count = min(count, self.max_bytes // tile_bytes)
        if self.max_patches is not None:
            if tile_patches > self.max_patches:
                raise BufferError(f"One CLIP tile needs {tile_patches} patches, "
                                  f"exceeding max_vision_batch_patches={self.max_patches}")
            count = min(count, self.max_patches // tile_patches)
        return count


def plan_tiles(groups: Sequence[Tensor], layouts: Sequence[ImageLayout], limits: TileLimits):
    """Create all cuts before any transfer, omitting the processor's padding.

    Every group is a view of [real tiles, C, side, side]. Bucket by source
    dtype so an adjacent FP64 input never promotes an FP32 image. A call
    may finish an earlier image and start one or more others. Original
    image indices are the only addresses used during fusion.
    """
    if not groups or len(groups) != len(layouts):
        raise ValueError("Expected one group of views for each AnyRes layout")
    buckets = defaultdict(list)
    for i, (group, layout) in enumerate(zip(groups, layouts, strict=True)):
        if group.ndim != 4 or len(group) != layout.tiles or not group.is_floating_point():
            raise ValueError("Expected real views matching the AnyRes layout")
        tile_bytes = group[0].numel() * group.element_size()
        patches = layout.patches ** 2
        buckets[(group.dtype, group.device, group.shape[1:], tile_bytes, patches)].append(i)

    calls = []
    for (_, _, _, size, patches), indices in buckets.items():
        capacity = limits.capacity(size, patches)
        parts, used = [], 0
        for i in indices:
            total = layouts[i].tiles
            first = 0
            while first < total:
                stop = min(total, first + capacity - used)
                parts.append(TileRange(i, first, stop, total))
                used += stop - first
                if used == capacity or len(parts) == limits.max_images:
                    calls.append(TileCall(tuple(parts), used, used * size, used * patches))
                    parts, used = [], 0
                first = stop
        if parts:
            calls.append(TileCall(tuple(parts), used, used * size, used * patches))
    return tuple(calls)


def _write_views(output: Tensor, views: Tensor, first: int, layout: ImageLayout, newline: Tensor):
    """Scatter rectangular intersections into a compact [tokens, hidden] matrix.

    Each visible patch has exactly one writer. The overview and all row
    terminators are written by the call containing tile zero. Explicit
    dimensions also handle extremely narrow inputs with zero visible width
    or height. Slice copies preserve autograd for training.
    """
    p, dim = layout.patches, output.shape[-1]
    height = layout.rows * p - 2 * layout.top
    width = layout.columns * p - 2 * layout.left
    raster = output[p * p:].view(height, width + 1, dim)
    if first == 0:
        output[:p * p].copy_(views[0])
        raster[:, -1].copy_(newline.to(output))
        first, views = 1, views[1:]
    for tile, features in enumerate(views.unbind(0), start=first):
        row, col = divmod(tile - 1, layout.columns)
        y, x = row * p - layout.top, col * p - layout.left
        top, bottom = max(0, y), min(height, y + p)
        left, right = max(0, x), min(width, x + p)
        if top < bottom and left < right:
            block = features.reshape(p, p, dim)
            raster[top:bottom, left:right].copy_(block[top - y:bottom - y, left - x:right - x])


def merge_resolved_tiles(views: Sequence[Tensor], layouts: Sequence[ImageLayout], newline: Tensor):
    """Copy cached tile matrices into private image buffers in occurrence order.

    A matrix may be reused for multiple images, multiple spatial positions
    and even both the overview and a detail tile. Apply geometry only
    during this copy. Never return an alias of the resident allocation.
    """
    if len(views) != sum(layout.tiles for layout in layouts):
        raise ValueError("Tile lookup did not return a complete image sequence")
    outputs = []
    cursor = 0
    for layout in layouts:
        target = views[cursor].new_empty((layout.tokens, newline.numel()))
        for offset in range(layout.tiles):
            tile = views[cursor + offset]
            if tile.dtype != target.dtype or tile.shape != (layout.patches ** 2, newline.numel()):
                raise ValueError("Cached tile disagrees with the current image layout")
            _write_views(target, tile[None], offset, layout, newline)
        cursor += layout.tiles
        outputs.append(target)
    return outputs


def _project_call(model, groups, layouts, outputs, call):
    """Keep temporary native inputs and projected views local to one call."""
    slices = [groups[p.image][p.first:p.stop] for p in call.parts]
    batch = slices[0] if len(slices) == 1 else torch.cat(slices)
    device = model.embedding.weight.device
    values = model.project_tiles(batch.to(device=device))
    width = model.config.text_config.hidden_size
    if (not isinstance(values, Tensor) or values.device != device or not values.is_floating_point()
            or values.shape != (call.tiles, call.patches // call.tiles, width)):
        raise ValueError("CLIP projection disagrees with the AnyRes tile layout")
    cursor = 0
    for part in call.parts:
        layout = layouts[part.image]
        if part.first == 0:
            outputs[part.image] = values.new_empty((layout.tokens, width))
        target = outputs[part.image]
        if target.dtype != values.dtype:
            raise ValueError("CLIP projection dtype changed within an image")
        end = cursor + part.stop - part.first
        _write_views(target, values[cursor:end], part.first, layout, model.image_newline)
        cursor = end


def project_anyres(
    model,
    groups: Sequence[Tensor],
    layouts: Sequence[ImageLayout],
    limits: TileLimits,
    *,
    on_call: Callable[[TileCall], None] | None = None,
) -> list[Tensor]:
    """Return one complete unpadded sequence per input, in occurrence order.

    Input validation belongs to the native processor or model. The plan
    covers only actual views. No joined image batch, full-resolution
    feature raster or list of all projected tile tensors is needed.
    With gradients enabled PyTorch may retain activations for backward.
    The caller can observe completed work but receives results only after
    every call succeeds.
    """
    calls = plan_tiles(groups, layouts, limits)
    outputs = [None] * len(layouts)
    for call in calls:
        _project_call(model, groups, layouts, outputs, call)
        if on_call is not None:
            on_call(call)
    return outputs
