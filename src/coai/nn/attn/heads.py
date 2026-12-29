"""Head sharing for projected multi-head, grouped-query and multi-query attention."""
# MQA reference: https://arxiv.org/abs/1911.02150
# GQA reference: https://arxiv.org/abs/2305.13245

import torch
from torch import Tensor

from ..functional import Backend, attend


def grouped_attention(
    query: Tensor, key: Tensor, value: Tensor, *, mask: Tensor | None = None,
    causal: bool = False, backend: Backend = "sdpa",
) -> Tensor:
    """Evaluate shared KV heads without storing repeated projections.

    Query head h reads KV head floor(h / group_size). A singleton group
    axis on K and V broadcasts over grouped queries. Explicit Flash uses
    four-dimensional tensors because the requested kernel expects that
    layout. All caches remain in their original, unexpanded KV geometry.
    """
    if any(item.ndim != 4 or not item.numel() for item in (query, key, value)):
        raise ValueError("Expected nonempty [batch, heads, time, width] projections")
    batch, heads, queries, width = query.shape
    kv_heads, keys = key.shape[1:3]
    if key.shape[:3] != value.shape[:3] or batch != key.size(0) or key.size(-1) != width:
        raise ValueError("Incompatible batch, key width or value geometry")
    if heads % kv_heads:
        raise ValueError("Query heads must divide into equally sized KV groups")
    groups = heads // kv_heads
    if groups == 1:
        return attend(query, key, value, mask=mask, causal=causal, backend=backend)
    if backend == "flash":
        return attend(
            query, key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1),
            mask=mask, causal=causal, backend=backend,
        )
    if mask is not None:
        # expand and unflatten are views. No per-head copy of a packed mask
        # is needed for eager, tiled or broadcast-capable SDPA backends.
        mask = torch.broadcast_to(mask, (batch, heads, queries, keys))
        mask = mask.unflatten(1, (kv_heads, groups))
    output = attend(
        query.unflatten(1, (kv_heads, groups)), key.unsqueeze(2), value.unsqueeze(2),
        mask=mask, causal=causal, backend=backend,
    )
    return output.flatten(1, 2)
