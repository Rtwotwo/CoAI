"""Copy full-history attention and recurrent state into retained rectangles.

Related primitives
------------------
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://docs.pytorch.org/docs/2.8/generated/torch.gather.html
https://docs.pytorch.org/docs/2.8/generated/torch.nonzero.html
https://docs.pytorch.org/docs/2.8/generated/torch.searchsorted.html

A freshly issued or repacked prompt is one contiguous span per row. Only
the suffix can contain interior holes. Keep these spans separate so long
media prefixes never need a gather index or a second per-layer KV buffer.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..cache_utils import DecoderCache
from ..generation.multimodal import MultimodalCache
from .ragged_plan import RaggedPlan


@dataclass(frozen=True, eq=False)
class SourceRow:
    """Location of a row within its immutable parent. No tensor is copied."""

    cache: MultimodalCache
    lane: int
    prompt_start: int
    prompt_length: int
    suffix_start: int

    @property
    def suffix(self) -> Tensor:
        return self.cache.key_mask[self.lane, self.suffix_start:]


def source_rows(plan: RaggedPlan, caches: tuple[MultimodalCache, ...], padding_side: str,
                rows: tuple[int, ...]) -> tuple[SourceRow, ...]:
    """Look up selected rows once. All forks reuse the original description."""
    selected = set(rows)
    mapping = {}
    for group, cache in zip(plan.groups, caches, strict=True):
        for lane, row in enumerate(group.rows):
            if row in selected:
                size = plan.lengths[row]
                start = group.width - size if padding_side == "left" else 0
                mapping[row] = SourceRow(cache, lane, start, size, group.width)
    return tuple(mapping[i] for i in rows)


def visible_lengths(sources: tuple[SourceRow, ...]) -> tuple[int, ...]:
    """Transfer only one suffix count per distinct source for the host planner."""
    if sources[0].suffix_start == sources[0].cache.length:
        return tuple(row.prompt_length for row in sources)
    distinct = tuple(dict.fromkeys(sources))
    counts = torch.stack([row.suffix.sum() for row in distinct]).tolist()
    sizes = {row: row.prompt_length + n for row, n in zip(distinct, counts, strict=True)}
    return tuple(sizes[row] for row in sources)


def _indices(valid: Tensor, count: int) -> Tensor:
    """Find the first location of each 1-based rank without a dynamic CUDA shape.

    For [True, False, True], the cumulative ranks are [1, 1, 2]. The
    left insertion points for [1, 2] are [0, 2]. The length is already
    known from admission. Calling nonzero here on CUDA would synchronize
    the stream for each source lane.
    """
    if valid.device.type == "cpu":
        return valid.nonzero(as_tuple=True)[0]
    ranks = valid.cumsum(0)
    wanted = torch.arange(1, count + 1, device=valid.device, dtype=ranks.dtype)
    return torch.searchsorted(ranks, wanted)


@dataclass(frozen=True, eq=False)
class _Segments:
    """One contiguous source span and an optional following suffix."""

    prompt: slice
    suffix: slice
    index: Tensor | None


def _segments(row: SourceRow, count: int) -> _Segments:
    end = row.prompt_start + row.prompt_length
    tail = count - row.prompt_length
    # Left alignment of the destination is independent of source padding.
    # A compact prompt with an adjacent unmasked suffix needs one copy.
    if tail == row.suffix.numel() and end == row.suffix_start:
        return _Segments(slice(row.prompt_start, end + tail), slice(0, 0), None)
    index = None
    if 0 < tail < row.suffix.numel():
        index = _indices(row.suffix, tail)
    stop = row.cache.length if tail else row.suffix_start
    return _Segments(slice(row.prompt_start, end), slice(row.suffix_start, stop), index)


def _copy(values: Tensor, output: Tensor, spans: _Segments) -> None:
    """Populate [heads, visible, head_dim] in place, including strided destinations."""
    prefix = values[:, spans.prompt]
    count = prefix.size(1)
    output[:, :count].copy_(prefix)
    if output.size(1) == count:
        return
    target = output[:, count:]
    tail = values[:, spans.suffix]
    if spans.index is None:
        target.copy_(tail)
    else:
        # Expand only the strides of the rank vector. The gather writes
        # directly into the final plane, even for a partially padded row.
        indices = spans.index[None, :, None].expand_as(target)
        torch.gather(tail, 1, indices, out=target)


def _rectangle(sources, lengths, width, padding_side, segments):
    """Allocate real independent output planes and zero every inaccessible slot."""
    first = sources[0].cache
    valid = first.key_mask.new_zeros(len(sources), width)
    lanes = []
    positions = []
    for dest, (row, count) in enumerate(zip(sources, lengths, strict=True)):
        start = width - count if padding_side == "left" else 0
        span = slice(start, start + count)
        valid[dest, span] = True
        if row not in segments:
            segments[row] = _segments(row, count)
        lanes.append((row, span, segments[row]))
        positions.append(row.cache.next_position[row.lane])

    layers = []
    for depth, layer in enumerate(first.kv.layers):
        planes = {}
        if "memory" in layer:
            # A delta matrix has head and channel axes but no position
            # axis. The convolution halo likewise advances only on visible
            # tokens. Copy directly into final storage, never coalesce
            # siblings as views of the same mutable input.
            for name, sample in layer.items():
                plane = sample.new_empty((len(lanes), *sample.shape[1:]))
                for dest, (row, _, _) in enumerate(lanes):
                    plane[dest].copy_(row.cache.kv.layers[depth][name][row.lane])
                planes[name] = plane
            layers.append(planes)
            continue
        for name, sample in layer.items():
            plane = sample.new_zeros(len(lanes), sample.size(1), width, sample.size(3))
            for dest, (row, span, parts) in enumerate(lanes):
                source = row.cache.kv.layers[depth][name][row.lane]
                _copy(source, plane[dest, :, span], parts)
            planes[name] = plane
        layers.append(planes)
    kv = DecoderCache(first.kv.owner, width, len(lanes), tuple(layers))
    return MultimodalCache(kv, valid, torch.stack(positions))


@torch.no_grad()
def copy_rectangles(sources: tuple[SourceRow, ...], plan: RaggedPlan,
                    padding_side: str) -> tuple[MultimodalCache, ...]:
    """Execute an admitted layout. Reuse suffix indices across layers and forks."""
    segments = {}
    return tuple(
        _rectangle([sources[i] for i in group.rows], [plan.lengths[i] for i in group.rows],
                   group.width, padding_side, segments)
        for group in plan.groups
    )
