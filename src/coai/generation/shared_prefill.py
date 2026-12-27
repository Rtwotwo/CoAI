"""Batch unrelated cold prompts while retaining shared prefix dependencies.

References
----------
https://www.usenix.org/conference/osdi22/presentation/yu
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

The scheduler has already reserved the maximum physical horizon of every
accepted request. This module only chooses the shape of each model call.
A change in shape must never invalidate admission, expose padded columns,
or give two rows write access to a page.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .decode_slots import _checked_planes
from .prefix.batch import needs_row_forward
from .prefill_inputs import collate_prompts
from .vision_suffix import SharedImagePrompt

if TYPE_CHECKING:
    from .shared_pages import PageLayout


@dataclass(frozen=True, slots=True)
class PromptRequest:
    """An owned processor result, its native layout and reserved decode horizon."""

    prompt: dict[str, Tensor]
    layout: "PageLayout"
    capacity: int


@dataclass(frozen=True, slots=True)
class ColdGroup:
    """Absolute indices of unique requests and the exclusive FIFO stop.

    Rows within [start, end) that are absent from indices are exact copies
    of preceding rows. They borrow the newly written prompt after scatter.
    """

    indices: tuple[int, ...]
    end: int
    columns: int


def select_group(model, requests, start, index, *, extra_columns, max_columns):
    """Select independent rows without crossing a dependency or an existing hit.

    A physical page can remain present after one of its ancestors is
    evicted. Even if such a row appears cold, the serial path must pin
    existing pages before allocating new ones. A collision on the first
    key also preserves the serial order for related prompts. The native
    matcher can then reuse the longest safe multimodal boundary.
    """
    if len(requests) - start < 2 or needs_row_forward(model):
        return None

    config = model.config
    can_pad = config.model_type in ("qwen2_5_vl", "qwen3_vl") or config.pad_token_id is not None
    roots, tails = set(), set()
    width = logical = columns = 0
    indices = []
    pixels_dtype = None
    end = start
    while end < len(requests):
        row = requests[end]
        layout = row.layout
        if layout.keys[-1] in tails:
            # The last key commits to every preceding block and its length.
            # Do not execute a second forward for a concurrent duplicate.
            logical += layout.length
            end += 1
            continue
        if layout.keys[0] in roots or any(key in index for key in layout.keys):
            break
        if not can_pad and width and width != layout.length:
            break
        pixels = row.prompt.get("pixel_values")
        dtype = (row.prompt.pixel_dtype if isinstance(row.prompt, SharedImagePrompt)
                 else pixels.dtype if pixels is not None else None)
        if dtype is not None:
            if pixels_dtype is not None and pixels_dtype != dtype:
                break
            pixels_dtype = dtype
        candidate = max(width, layout.length) * (len(indices) + 1)
        # Leave enough room for every later row to miss the cache. A
        # duplicate in this group costs zero physical forward columns.
        if candidate > min(max_columns, logical + layout.length + extra_columns):
            break
        columns = candidate
        width = max(width, layout.length)
        logical += layout.length
        indices.append(end)
        roots.add(layout.keys[0])
        tails.add(layout.keys[-1])
        end += 1
    return ColdGroup(tuple(indices), end, columns) if len(indices) > 1 else None


def cold_forward(model, inputs):
    """Preserve right padding until the original row lengths are restored."""
    if model.config.model_type == "llama4":
        return model.forward_features(**inputs, use_cache=True)
    return model.prefill_suffix(inputs, None)


@dataclass(frozen=True, slots=True)
class BatchOutput:
    """Only live until page capture. No hidden vectors enter the prefix index."""

    planes: tuple[Tensor, ...]
    cursors: tuple[dict[int, int], ...]
    next_position: Tensor
    predictions: tuple[tuple[int, float], ...]


def _boundaries(layouts, positions, next_position):
    """Read native text coordinates in a single host transfer for all rows.

    For multimodal RoPE, the final visual coordinate need not equal the
    next text position. Read that cursor from the model even when a row
    consists only of media. Internal stops are complete native blocks.
    """
    if positions.ndim == 3:
        positions = positions[0]
    if positions.ndim != 2 or positions.shape[0] != len(layouts):
        raise ValueError("Invalid native position grid for a cold batch")
    entries = [(i, n) for i, layout in enumerate(layouts)
               for n in layout.stops if 0 < n < layout.length]
    values = next_position
    if entries:
        offsets = [i * positions.size(1) + n - 1 for i, n in entries]
        ids = torch.tensor(offsets, dtype=torch.long, device=positions.device)
        internal = positions.flatten().index_select(0, ids) + 1
        values = torch.cat((next_position, internal))
    host = values.tolist()
    result = tuple({layout.length: host[i]} for i, layout in enumerate(layouts))
    for (row, stop), value in zip(entries, host[len(layouts):], strict=True):
        result[row][stop] = value
    return result


def evaluate_group(model, rows, columns, storage, owner, greedy, *, vision=None):
    """Run one native forward and select the last visible vector in each row."""
    layouts = tuple(row.layout for row in rows)
    if vision is not None and any(layout.images for layout in layouts):
        inputs = vision.prepare(model, [(row.prompt, row.layout, 0) for row in rows], cold=True)
    else:
        inputs = collate_prompts(model.config, [row.prompt for row in rows], device=storage.device)
    batch, width = inputs["input_ids"].shape
    if batch != len(rows) or batch * width != columns:
        raise RuntimeError("Padded input exceeds its planned cold batch")
    result = cold_forward(model, inputs)
    cache = result.past_key_values
    planes = _checked_planes(cache, batch)
    ref = planes[0]
    if (cache.kv.owner is not owner or len(planes) != storage.size(0)
            or ref.device != storage.device or ref.dtype != storage.dtype
            or ref.shape[1::2] != storage.shape[2:] or cache.length != width
            or not torch.equal(cache.key_mask, inputs["attention_mask"])):
        raise ValueError("Native prefill returned incompatible batched KV or visibility")
    hidden = result.last_hidden_state
    if hidden.ndim != 3 or hidden.shape[:2] != (batch, width):
        raise ValueError("Expected batched features at every physical position")
    last = torch.tensor([layout.length - 1 for layout in layouts], device=storage.device)
    selected = hidden[torch.arange(batch, device=storage.device), last]
    predictions = tuple(greedy(model.lm_head(selected)))
    if len(predictions) != batch:
        raise ValueError("Incomplete next-token predictions for a cold batch")
    cursors = _boundaries(layouts, result.position_ids, cache.next_position)
    # A view of a large temporary position grid must not escape prefill.
    return BatchOutput(planes, cursors, cache.next_position.clone(), predictions)
