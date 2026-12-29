"""Inference-only grouped attention over an external, tiled prefix.

The caller supplies a bounded scratch tile and a reader for one layer.
History lives outside the query batch. No past K/V is concatenated with
new columns or repeated along the grouped-query head dimension.

Online normalization and tiled attention
https://arxiv.org/abs/1805.02867
https://arxiv.org/abs/2205.14135
Block-addressed KV and independent request lifetimes
https://arxiv.org/abs/2309.06180
"""

from typing import Protocol

import torch
from torch import Tensor


class PrefixReader(Protocol):
    """A reader owns its scratch until the current layer finishes.

    read(start, stop) returns two FP32 [batch, kv_heads, stop-start, width]
    views. The next call can overwrite both. The history is right aligned,
    so column length - 1 is the immediate predecessor of query zero.
    """

    length: int
    capacity: int

    def read(self, start: int, stop: int) -> tuple[Tensor, Tensor]: ...


def _update(query, key, value, visible, state):
    """Update one unnormalized FP32 attention numerator and its partition.

    A row with no visible keys must keep zero mass, even if its first
    several tiles are empty. Preserve the true negative-infinity maximum
    and use a finite origin only in the exponentiation.
    """
    maximum, partition, numerator = state
    batch, heads, flat, _ = query.shape
    time = visible.size(1)
    scores = (query @ key.transpose(-1, -2)).view(batch, heads, flat // time, time, -1)
    scores.masked_fill_(~visible[:, None, None], -torch.inf)
    scores = scores.flatten(2, 3)
    updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
    origin = updated.masked_fill(updated.isneginf(), 0.)
    carry = (maximum - origin).exp_()
    weights = scores.sub_(origin).exp_()
    partition.mul_(carry).add_(weights.sum(-1, keepdim=True))
    numerator.mul_(carry).add_(weights @ value)
    return updated, partition, numerator


def _block(query, key, value, valid, past, begin, end, window, tile, scale):
    batch, heads, _, width = query.shape
    time, kv_heads = end - begin, key.size(1)
    groups = heads // kv_heads
    # Folding groups into the query axis makes the key and value tensors
    # usable by ordinary batched matmul with no head expansion.
    q = query[:, :, begin:end].float().reshape(batch, kv_heads, groups * time, width) * scale
    maximum = q.new_full((*q.shape[:-1], 1), -torch.inf)
    state = maximum, torch.zeros_like(maximum), torch.zeros_like(q)
    absolute = past.length
    positions = torch.arange(absolute + begin, absolute + end, device=query.device)
    first = 0 if window is None else max(0, absolute + begin + 1 - window)
    for start in range(first, absolute, max(1, past.capacity)):
        stop = min(absolute, start + past.capacity)
        k, v = past.read(start, stop)
        columns = torch.arange(start, stop, device=query.device)
        visible = valid[:, None, start:stop].expand(batch, time, stop - start)
        if window is not None:
            visible = visible & (positions[:, None] - columns < window)
        state = _update(q, k, v, visible, state)

    # Projected suffix columns are already resident. They never occupy
    # the history buffer. They share the same normalizer as the old keys.
    for start in range(max(first, absolute), absolute + end, tile):
        stop = min(absolute + end, start + tile)
        columns = torch.arange(start, stop, device=query.device)
        distance = positions[:, None] - columns
        visible = distance >= 0
        if window is not None:
            visible &= distance < window
        visible = valid[:, None, start:stop] & visible
        span = slice(start - absolute, stop - absolute)
        state = _update(q, key[:, :, span].float(), value[:, :, span].float(), visible, state)
    _, partition, numerator = state
    numerator.div_(partition.masked_fill_(partition == 0, 1.))
    return numerator.reshape(batch, heads, time, width).to(query.dtype)


@torch.no_grad()
def streamed_prefix_attention(
    query: Tensor, key: Tensor, value: Tensor, valid: Tensor, past: PrefixReader, *,
    window: int | None = None, query_tile: int = 128,
) -> Tensor:
    """Compute causal GQA without materializing any complete prefix layer.

    Args:
        query: Rotated or position-free queries [B, query_heads, suffix, D].
        key: Corresponding suffix keys [B, kv_heads, suffix, D].
        value: Suffix values with the same shape as key.
        valid: Boolean key validity for historical columns followed by the
            new suffix. Padding occupies physical positions in local windows.
        past: Reusable FP32 key/value tile, valid until the next read.
        window: Number of visible physical columns including the query.
        query_tile: Maximum queries and direct suffix keys in one reduction.

    Returns:
        A tensor matching query's shape and dtype. Empty rows give zeros.
        This path is for immutable inference snapshots and has no backward.
    """
    if (query.ndim != 4 or key.ndim != 4 or value.shape != key.shape or
            not query.numel() or not key.numel() or query.size(0) != key.size(0)
            or query.shape[2:] != key.shape[2:] or query.size(1) % key.size(1)
            or query.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or any(t.device != query.device or t.dtype != query.dtype for t in (key, value))):
        raise ValueError("Expected aligned FP32, FP16 or BF16 grouped query, key and value tensors")
    if type(query_tile) is not int or query_tile < 1:
        raise ValueError("query_tile must be positive")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("Invalid local window")
    if (type(past.length) is not int or past.length < 0 or type(past.capacity) is not int
            or past.capacity < 0 or (past.length and window != 1 and not past.capacity)):
        raise ValueError("Invalid prefix length or tile capacity")
    if (valid.shape != (query.size(0), past.length + query.size(2))
            or valid.dtype != torch.bool or valid.device != query.device):
        raise ValueError("Key validity must cover the complete physical history and suffix")
    output = torch.empty_like(query)
    scale = query.size(-1) ** -0.5
    with torch.autocast(device_type=query.device.type, enabled=False):
        for begin in range(0, query.size(2), query_tile):
            end = min(begin + query_tile, query.size(2))
            output[:, :, begin:end] = _block(
                query, key, value, valid, past, begin, end, window, query_tile, scale,
            )
    return output
