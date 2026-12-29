"""Ragged suffix preparation for multimodal paged attention.

References
----------
https://docs.flashinfer.ai/tutorials/kv_layout.html
https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

A request has three different offsets. Its physical prefix length defines
visibility, its rotary cursor positions new tokens, and its packed offset
addresses the temporary projections. None can substitute for another.
"""

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..ops.attn.paged_extend import PagedExtend
from .paged_suffix import _prepare, boundary_cursors, run_layers
from .prefill_inputs import collate_prompts
from .prefix.batch import needs_row_forward
from .vision_suffix import host_suffix

if TYPE_CHECKING:
    from .shared_prefill import PromptRequest


@dataclass(frozen=True, slots=True)
class Extension:
    """One unique partial hit. The scheduler owns all pages until capture."""

    index: int
    start: int
    cursor: int
    borrowed: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SuffixGroup:
    """FIFO span ending at end, excluding exact aliases from the model call."""

    leaders: tuple[Extension, ...]
    end: int
    columns: int


def select_suffix(model, requests, start, index, match, page_size, max_columns):
    """Find a prefix of independent edits that can share one decoder call.

    All pages through the last reused page must already exist. Missing
    ancestors of retained pages require the ordinary repair path. If two
    suffixes would create the same page, publish the first one and run
    lookup again. A complete duplicate can instead wait for its leader.
    """
    if len(requests) - start < 2 or needs_row_forward(model):
        return None
    leaders = []
    writes, tails = set(), set()
    columns = 0
    end = start
    namespace = requests[start].layout.keys[0][0]
    while end < len(requests):
        layout = requests[end].layout
        if layout.keys[0][0] != namespace:
            break
        if layout.keys[-1] in tails:
            end += 1
            continue
        stop, cursor, prediction = match(layout)
        if not stop or prediction is not None or columns + layout.length - stop > max_columns:
            break
        borrowed = []
        for key in layout.keys:
            entry = index.get(key)
            if entry is None:
                break
            borrowed.append(next(iter(entry.pages)))
        missing = layout.keys[len(borrowed):]
        if (not missing or len(borrowed) * page_size < stop
                or any(key in index or key in writes for key in missing)):
            break
        leaders.append(Extension(end, stop, cursor, tuple(borrowed)))
        columns += layout.length - stop
        writes.update(missing)
        tails.add(layout.keys[-1])
        end += 1
    return SuffixGroup(tuple(leaders), end, columns) if len(leaders) > 1 else None


def suffix_inputs(model, prompt, layout, start, page_size, device):
    """Stage only text IDs for a text edit and preserve whole spans for media."""
    if start >= layout.media_end:
        return {"input_ids": prompt["input_ids"][:, start:].to(device=device)}
    if layout.images:
        return host_suffix(model.config, prompt, layout, start, device)
    inputs = collate_prompts(model.config, (prompt,), device=device)
    rows, _ = model.plan_prefix(inputs, page_size)
    row, = rows
    for i, block in enumerate(row.blocks):
        if block.stop == start:
            return row.suffix(i + 1)
    raise ValueError("An image extension must begin at a complete native boundary")


@dataclass(frozen=True, slots=True)
class PackedOutput:
    """Only new tokens are retained. No padded activation enters the index."""

    planes: tuple[Tensor, ...]
    cursors: tuple[dict[int, int], ...]
    next_position: Tensor
    predictions: tuple[tuple[int, float], ...]


def _ranges(starts, lengths, device):
    """Build short coordinate runs on the host and stage them in one copy."""
    values = torch.cat([torch.arange(s, s + n, device="cpu", dtype=torch.long)
                        for s, n in zip(starts, lengths, strict=True)])
    return values[None].to(device=device)


def _text(model, rows, leaders, lengths, device):
    """Preserve a single embedding lookup and transfer for all text edits."""
    ids = torch.cat([row.prompt["input_ids"][:, item.start:]
                     for row, item in zip(rows, leaders, strict=True)], dim=1)
    states = model.embedding(ids.to(device=device))
    positions = _ranges((item.cursor for item in leaders), lengths, device)
    cursors = []
    for row, item in zip(rows, leaders, strict=True):
        layout = row.layout
        base = item.cursor - item.start
        mapping = {n: base + n for n in layout.stops if n > item.start}
        mapping[layout.length] = base + layout.length
        cursors.append(mapping)
    return states, positions, (), tuple(cursors)


def _with_media(model, rows, leaders, lengths, page_size, device, vision):
    """Restore per-row projection order before packing the language backbone.

    A text-only row next to Qwen image tokens gets a diagonal three-axis
    position grid. DeepStack residual slots are local to the unpadded row
    and must be translated exactly once before the first layer runs.
    """
    states, grids, cursors, updates = [], [], [], []
    offset = 0
    if vision is None:
        prepared = (suffix_inputs(model, row.prompt, row.layout, item.start, page_size, device)
                    for row, item in zip(rows, leaders, strict=True))
    else:
        prepared = vision.prepare(model, [(row.prompt, row.layout, item.start)
                                          for row, item in zip(rows, leaders, strict=True)])
    for row, item, length, inputs in zip(rows, leaders, lengths, prepared, strict=True):
        suffix = _prepare(model, inputs, item.cursor, length)
        states.append(suffix.states)
        grids.append(suffix.positions)
        cursors.append(boundary_cursors(suffix, row.layout, item.start, item.cursor))
        updates.extend((slots + offset, residuals) for slots, residuals in suffix.injections)
        offset += length
    if any(grid.ndim == 3 for grid in grids):
        grids = [grid if grid.ndim == 3 else grid[None].expand(3, -1, -1) for grid in grids]
    if len(updates) > 1:
        # One update per affected layer, even with several independent images.
        slots, residuals = zip(*updates, strict=True)
        updates = [(torch.cat(slots), tuple(torch.cat(level) for level in zip(*residuals, strict=True)))]
    return torch.cat(states, dim=1), torch.cat(grids, dim=-1), tuple(updates), tuple(cursors)


@torch.inference_mode()
def evaluate_suffixes(model, decoder, rows: tuple["PromptRequest", ...], group: SuffixGroup,
                      storage, page_size, backend, greedy, *, vision=None) -> PackedOutput:
    """Run all decoder layers on one compact sequence with isolated attention."""
    leaders = group.leaders
    lengths = tuple(row.layout.length - item.start for row, item in zip(rows, leaders, strict=True))
    if model.training or min(lengths) <= 0 or sum(lengths) != group.columns:
        raise ValueError("Invalid packed suffix plan for an inference model")
    starts = tuple(item.start for item in leaders)
    pages = tuple(item.borrowed[:(item.start + page_size - 1) // page_size] for item in leaders)
    table = PagedExtend(storage, page_size, starts, pages, backend=backend, suffix_lengths=lengths)
    device = storage.device
    if all(item.start >= row.layout.media_end for row, item in zip(rows, leaders, strict=True)):
        values = _text(model, rows, leaders, lengths, device)
    else:
        values = _with_media(model, rows, leaders, lengths, page_size, device, vision)
    states, positions, injections, cursors = values
    if states.shape[:2] != (1, group.columns) or positions.size(-1) != group.columns:
        raise RuntimeError("Packed activations disagree with the admission plan")
    physical = _ranges(starts, lengths, device) if model.config.model_type == "llama4" else None
    states, planes = run_layers(model, decoder, states, positions, physical, table,
                                retain=True, injections=injections)
    last = torch.tensor([n - 1 for n in accumulate(lengths)], dtype=torch.long, device=device)
    hidden = states[0].index_select(0, last)
    predictions = tuple(greedy(model.lm_head(decoder.norm(hidden))))
    if len(predictions) != len(rows):
        raise RuntimeError("Incomplete predictions for a packed suffix batch")
    ends = [mapping[row.layout.length] for row, mapping in zip(rows, cursors, strict=True)]
    return PackedOutput(planes, cursors, torch.tensor(ends, device=device, dtype=torch.long), predictions)
