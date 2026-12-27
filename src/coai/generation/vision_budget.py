"""Plan bounded vision calls using native image and patch geometry.

The encoder work and the retained feature cache have separate lifetimes.
These limits apply after content deduplication and before packing. They
cover input tensor payloads and spatial patch positions, not activation
storage or allocator overhead.

References
----------
https://docs.vllm.ai/en/latest/api/vllm/v1/core/encoder_cache_manager/
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from .prefill_inputs import _PIXTRAL, _QWEN


@dataclass(frozen=True, slots=True)
class VisionWorkInfo:
    """Cumulative physical work since the last engine reset.

    Images count the units passed to the encoder, including individual
    Llama 4 and InternVL tiles. A complete AnyRes group counts once
    upon completion. peak_images counts the distinct images touched by
    one call, including partially projected AnyRes images.
    Input bytes include processed pixels and any pixel visibility masks
    before model-internal casts. Small CPU grid and size tables are excluded.
    Patches count pre-merge grid positions, including inter-image padding.
    A cache hit contributes no work. Successful tower calls still count
    when a later call or decoder step fails.
    """

    batches: int = 0
    images: int = 0
    input_bytes: int = 0
    padding_bytes: int = 0
    patches: int = 0
    padding_patches: int = 0
    peak_input_bytes: int = 0
    peak_patches: int = 0
    peak_images: int = 0

    def record(self, call, *, completed=None):
        """Count touched units separately from completed multi-call images."""
        count = len(call.indices)
        return VisionWorkInfo(
            batches=self.batches + 1,
            images=self.images + (count if completed is None else completed),
            input_bytes=self.input_bytes + call.input_bytes,
            padding_bytes=self.padding_bytes + call.padding_bytes,
            patches=self.patches + call.patches,
            padding_patches=self.padding_patches + call.padding_patches,
            peak_input_bytes=max(self.peak_input_bytes, call.input_bytes),
            peak_patches=max(self.peak_patches, call.patches),
            peak_images=max(self.peak_images, count),
        )


@dataclass(frozen=True, slots=True)
class AnyResWorkInfo:
    """Physical CLIP view counters for opt-in LLaVA-NeXT splitting.

    Count real views including overviews, never padded slots. A repeated
    image coalesced by the projection cache contributes only once. A split
    image is counted on its final successful call. Statistics survive
    namespace cleanup and are cleared by engine reset.
    """

    tiles: int = 0
    peak_tiles: int = 0
    split_images: int = 0

    def record(self, call):
        return AnyResWorkInfo(
            tiles=self.tiles + call.tiles,
            peak_tiles=max(self.peak_tiles, call.tiles),
            split_images=self.split_images + call.split_images,
        )


@dataclass(frozen=True, slots=True)
class _Unit:
    """Cost of one indivisible projection. Only Pixtral joins rectangles."""

    index: int
    input_bytes: int
    patches: int
    height: int = 0
    width: int = 0


@dataclass(frozen=True, slots=True)
class VisionCall:
    """Indices into the deduplicated miss list, with no tensor ownership."""

    indices: tuple[int, ...]
    input_bytes: int
    patches: int
    padding_bytes: int
    padding_patches: int


def _patch_shape(config):
    size = config.vision_config.patch_size
    return (size, size) if isinstance(size, int) else tuple(size)


def _unit(config, item, index):
    """Read shapes, strides and dtypes only. No host-device synchronization."""
    pixels = item.pixels
    size = pixels.numel() * pixels.element_size()
    if item.mask is not None:
        size += item.mask.numel() * item.mask.element_size()
    family = config.model_type
    if family in _QWEN:
        # Each packed row already contains the temporal patch dimension.
        return _Unit(index, size, pixels.size(0))

    ph, pw = _patch_shape(config)
    h, w = pixels.shape[-2:]
    # CHW for Pixtral and masked encoders, NCHW for CLIP crops and tiles.
    # Conv2d discards incomplete boundary patches (e.g. SmolVLM 512 / 14).
    patches = prod(pixels.shape[:-3]) * (h // ph) * (w // pw)
    if family in _PIXTRAL:
        return _Unit(index, size, patches, h, w)
    return _Unit(index, size, patches)


@dataclass(frozen=True, slots=True)
class VisionBudget:
    """Per-call upper bounds, independent of queue and retained state limits."""

    max_images: int
    max_bytes: int | None = None
    max_patches: int | None = None

    def __post_init__(self):
        if type(self.max_images) is not int or self.max_images < 1:
            raise ValueError("max_vision_batch_images must be a positive integer")
        for name, value in (("bytes", self.max_bytes), ("patches", self.max_patches)):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"max_vision_batch_{name} must be a positive integer or None")

    @property
    def bounded(self):
        return self.max_bytes is not None or self.max_patches is not None

    def check(self, config, item, index):
        """Fail even on a potential cache hit. It may be evicted at admission."""
        unit = _unit(config, item, index)
        if self.max_bytes is not None and unit.input_bytes > self.max_bytes:
            raise BufferError(f"Vision unit {index} needs {unit.input_bytes} bytes, "
                              f"exceeding max_vision_batch_bytes={self.max_bytes}")
        if self.max_patches is not None and unit.patches > self.max_patches:
            raise BufferError(f"Vision unit {index} needs {unit.patches} patches, "
                              f"exceeding max_vision_batch_patches={self.max_patches}")
        return unit

    def _fits(self, size, patches):
        return ((self.max_bytes is None or size <= self.max_bytes)
                and (self.max_patches is None or patches <= self.max_patches))

    def plan(self, config, items, *, serial=False):
        """Compute the complete schedule before the first tower call.

        Dtype buckets cannot be joined without changing input values.
        Preserve first-seen order for the count-only baseline. For ragged
        Pixtral batches compare two partitions and scatter the outputs
        back to the original order. Other families have additive costs.
        """
        buckets = defaultdict(list)
        for index, item in enumerate(items):
            buckets[item.pixels.dtype].append(self.check(config, item, index))
        limit = 1 if serial else self.max_images
        calls = []
        for units in buckets.values():
            if units[0].height:
                calls.extend(self._rectangles(units, _patch_shape(config), limit))
            else:
                calls.extend(self._additive(units, limit))
        return tuple(calls)

    def _additive(self, units, limit):
        """Take the longest fitting contiguous prefix in linear time."""
        indices = []
        size = patches = 0
        for unit in units:
            if len(indices) == limit or not self._fits(size + unit.input_bytes, patches + unit.patches):
                yield VisionCall(tuple(indices), size, patches, 0, 0)
                indices = []
                size = patches = 0
            indices.append(unit.index)
            size += unit.input_bytes
            patches += unit.patches
        if indices:
            yield VisionCall(tuple(indices), size, patches, 0, 0)

    def _rectangles(self, units, patch, limit):
        """Prefer fewer launches, then fewer staged bytes and patch positions."""
        if not self.bounded or limit == 1:
            return [_canvas(units[i:i + limit], patch) for i in range(0, len(units), limit)]
        if all((u.height, u.width) == (units[0].height, units[0].width) for u in units):
            return list(self._additive(units, limit))

        # Grouping by aspect ratio avoids the common alternating portrait
        # and landscape worst case. Keep FIFO on equal costs so reordering
        # cannot silently change a count-only workload.
        ordered = sorted(units, key=lambda u: (Fraction(u.height, u.width), u.input_bytes))
        result = self._partition(units, patch, limit)
        if units != ordered:
            candidate = self._partition(ordered, patch, limit)
            if candidate[0] < result[0]:
                result = candidate
        return result[1]

    def _partition(self, units, patch, limit):
        """Optimize contiguous cuts in O(n * limit) time and O(n) space.

        The recurrence prices each possible first call plus the best
        remaining suffix. Input bytes and patches grow monotonically with
        either image count or canvas extent, so the first overflow ends
        the search at a given start. This optimizes a fixed ordering only.
        """
        n = len(units)
        costs = [None] * (n + 1)
        ends = [0] * n
        costs[n] = (0, 0, 0)
        ph, pw = patch
        stride = units[0].input_bytes // (units[0].height * units[0].width)
        for start in reversed(range(n)):
            h = w = 0
            for i in range(start, min(n, start + limit)):
                unit = units[i]
                h, w = max(h, unit.height), max(w, unit.width)
                count = i - start + 1
                size = count * stride * h * w
                patches = count * (h // ph) * (w // pw)
                if not self._fits(size, patches):
                    break
                calls, tail_bytes, tail_patches = costs[i + 1]
                candidate = calls + 1, size + tail_bytes, patches + tail_patches
                if costs[start] is None or candidate <= costs[start]:
                    costs[start], ends[start] = candidate, i + 1
            if costs[start] is None:
                raise BufferError("No legal partition of the vision input")
        start, plan = 0, []
        while start < n:
            end = ends[start]
            plan.append(_canvas(units[start:end], patch))
            start = end
        return costs[0], plan


def _canvas(units, patch):
    """Charge the same rectangular payload as the native Pixtral patch stem."""
    ph, pw = patch
    h = max(u.height for u in units)
    w = max(u.width for u in units)
    first = units[0]
    stride = first.input_bytes // (first.height * first.width)
    size = len(units) * stride * h * w
    patches = len(units) * (h // ph) * (w // pw)
    return VisionCall(tuple(u.index for u in units), size, patches,
                      size - sum(u.input_bytes for u in units),
                      patches - sum(u.patches for u in units))
