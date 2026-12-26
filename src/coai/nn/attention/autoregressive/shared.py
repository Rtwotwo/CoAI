"""Causal grouped attention for many continuations of the same prefix.

Based on the shared/private decomposition in Hydragen
https://arxiv.org/abs/2402.05099
and the associative attention merge in FlashInfer
https://flashinfer.ai/2024/02/02/cascade-inference.html

This PyTorch implementation exposes the reduction, including empty tiles,
for numerical comparison and gradient tests. No fused kernel is required.
"""

import math

import torch
from torch import Tensor


def shared_prefix_attention(
    query: Tensor, key: Tensor, value: Tensor, prefix_key: Tensor, prefix_value: Tensor,
    *, prefix_mask: Tensor, suffix_mask: Tensor, tile_size: int = 128,
    scale: float | None = None, softcap: float | None = None, window: int | None = None,
    window_prefix: bool = False,
) -> Tensor:
    """Attend to read-only shared history and a private causal suffix.

    Args:
        query: Rotated queries [batch, branches, heads, time, width].
        key: Rotated private keys [batch, branches, kv_heads, time, width].
        value: Private values with the same geometry as key.
        prefix_key: Rotated history [batch, kv_heads, history, width].
        prefix_value: Cached values with the same geometry as prefix_key.
        prefix_mask: Valid keys in the shared context [batch, history].
        suffix_mask: Valid private keys [batch, branches, time].
        tile_size: Maximum queries and keys per branch in a score tile.
        scale: Optional query multiplier. Defaults to inverse square root of width.
        softcap: Optional Gemma 2 tanh cap applied before masking either partition.
        window: Optional number of visible private answer keys, including self.
        window_prefix: Extend the window to physical prompt positions as in
            Gemma 3 local attention. PaliGemma 2 keeps the prefix global.
            https://arxiv.org/abs/2503.19786

    Returns:
        A tensor with the shape of query and dtype of value. Both masks are boolean
        key masks. Rows without a single visible key return zeros.

    Each prompt and KV head is one independent matrix product. Folding
    candidate and grouped query axes into the row count lets a prefix tile
    serve every candidate without copying its keys or values. The suffix
    stays private and costs quadratic work in the continuation length.
    """
    if query.ndim != 5 or key.ndim != 5 or prefix_key.ndim != 4 or not query.numel():
        raise ValueError("Expected nonempty five-axis branches and a four-axis prefix")
    batch, branches, heads, time, width = query.shape
    kv, history = key.size(2), prefix_key.size(2)
    if (not kv or heads % kv or key.shape != (batch, branches, kv, time, width)
            or key.shape != value.shape or prefix_key.shape != (batch, kv, history, width)
            or prefix_key.shape != prefix_value.shape):
        raise ValueError("Inconsistent shared attention head geometry")
    # RoPE can promote Q and K without changing V. Keep FP32 accumulation
    # for these mixed projections and reject a changed cache precision.
    mixed = query.dtype == torch.float32 and value.dtype in (torch.float16, torch.bfloat16)
    if (not query.is_floating_point() or key.dtype != query.dtype or prefix_key.dtype != key.dtype
            or prefix_value.dtype != value.dtype or (value.dtype != query.dtype and not mixed)
            or any(x.device != query.device for x in (key, value, prefix_key, prefix_value))):
        raise ValueError("Use matching floating projections and cache dtypes on one device")
    if (prefix_mask.shape != (batch, history) or suffix_mask.shape != (batch, branches, time)
            or any(x.dtype != torch.bool or x.device != query.device for x in (prefix_mask, suffix_mask))):
        raise ValueError("Boolean key masks must match the prefix and suffix layouts")
    if type(tile_size) is not int or tile_size <= 0:
        raise ValueError("tile_size must be a positive integer")

    scale = width ** -0.5 if scale is None else scale
    if not 0 < scale < math.inf or (softcap is not None and not 0 < softcap < math.inf):
        raise ValueError("Shared attention scales and caps must be positive and finite")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("Shared attention window must be a positive integer")

    def cap(scores):
        # Gemma 2 applies the nonlinearity to finite scores before masking.
        # https://arxiv.org/abs/2408.00118
        return scores if softcap is None else torch.tanh(scores / softcap) * softcap

    groups = heads // kv
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    floor = torch.finfo(dtype).min
    with torch.autocast(device_type=query.device.type, enabled=False):
        # Limit both score axes. A long private answer must not allocate
        # a dense time-by-time causal mask before processing shared KV.
        outputs = []
        private_k = key.transpose(1, 2)
        private_v = value.transpose(1, 2)
        for begin in range(0, time, tile_size):
            end = min(begin + tile_size, time)
            rows = end - begin
            positions = torch.arange(begin, end, device=query.device)
            q = query[..., begin:end, :].unflatten(2, (kv, groups))
            q = q.transpose(1, 2).flatten(3, 4).to(dtype) * scale
            # The finite initial max gives zero weights for fully masked
            # tiles without ever taking exp(-inf - -inf).
            maximum = q.new_full((*q.shape[:-1], 1), floor)
            mass = torch.zeros_like(maximum)
            total = torch.zeros_like(q)
            lower = 0 if window is None else max(0, begin + 1 - window)
            for start in range(lower, end, tile_size):
                stop = min(start + tile_size, end)
                span = slice(start, stop)
                columns = torch.arange(start, stop, device=query.device)
                visible = columns <= positions[:, None]
                if window is not None:
                    visible &= columns >= positions[:, None] + 1 - window
                allowed = visible & suffix_mask[:, None, :, None, None, span]
                scores = cap(q @ private_k[..., span, :].to(dtype).transpose(-1, -2))
                scores = scores.unflatten(-2, (groups, rows))
                scores = scores.masked_fill(~allowed, -torch.inf).flatten(3, 4)
                updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                correction = (maximum - updated).exp()
                weights = (scores - updated).exp()
                mass = mass * correction + weights.sum(-1, keepdim=True)
                total = total * correction + weights @ private_v[..., span, :].to(dtype)
                maximum = updated

            # Fold the branch axis into the query dimension only for the
            # read-only prefix. No prompt keys are repeated across siblings.
            q = q.flatten(2, 3)
            maximum = maximum.flatten(2, 3)
            mass = mass.flatten(2, 3)
            total = total.flatten(2, 3)
            first = 0
            if window_prefix and window is not None:
                first = max(0, history + begin + 1 - window)
                row = positions.repeat(branches * groups)
                oldest = history + row[:, None] + 1 - window
            for start in range(first, history, tile_size):
                span = slice(start, start + tile_size)
                keys = prefix_key[:, :, span].to(dtype)
                scores = cap(q @ keys.transpose(-1, -2))
                scores = scores.masked_fill(~prefix_mask[:, None, None, span], -torch.inf)
                if window_prefix and window is not None:
                    columns = torch.arange(start, start + keys.size(2), device=query.device)
                    scores = scores.masked_fill(columns < oldest, -torch.inf)
                updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                correction = (maximum - updated).exp()
                weights = (scores - updated).exp()
                mass = mass * correction + weights.sum(-1, keepdim=True)
                total = total * correction + weights @ prefix_value[:, :, span].to(dtype)
                maximum = updated

            # Every nonempty softmax has mass >= 1 after max subtraction.
            result = (total / mass.clamp_min(1.)).unflatten(2, (branches, groups, rows))
            outputs.append(result.transpose(1, 2).flatten(2, 3).to(value.dtype))
        return torch.cat(outputs, -2) if len(outputs) > 1 else outputs[0]
