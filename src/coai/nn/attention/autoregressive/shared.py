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
        tile_size: Maximum number of shared keys in a score tile.
        scale: Optional query multiplier. Defaults to inverse square root of width.
        softcap: Optional Gemma 2 tanh cap applied before masking either partition.
        window: Optional number of visible private answer keys, including self.
        window_prefix: Extend the window to physical prompt positions as in
            Gemma 3 local attention. PaliGemma 2 keeps the prefix global.
            https://arxiv.org/abs/2503.19786

    Returns:
        A tensor with the shape and dtype of query. Both masks are boolean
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
    if not query.is_floating_point() or any(
        x.device != query.device or x.dtype != query.dtype for x in (key, value, prefix_key, prefix_value)
    ):
        raise ValueError("Use a common floating dtype and device for all projections")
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
        # First reduce the private suffix. Causal visibility restarts at
        # the first private key for every prompt and every continuation.
        q = query.unflatten(2, (kv, groups)).transpose(1, 2).flatten(3, 4).to(dtype) * scale
        k = key.transpose(1, 2).to(dtype)
        v = value.transpose(1, 2).to(dtype)
        logits = cap(q @ k.transpose(-2, -1)).unflatten(-2, (groups, time))
        triangle = torch.ones(time, time, dtype=torch.bool, device=query.device).tril()
        if window is not None:
            triangle = triangle.triu(1 - window)
        visible = suffix_mask[:, None, :, None, None, :] & triangle
        logits = logits.masked_fill(~visible, -torch.inf).flatten(3, 4)
        # A finite floor for the running max keeps empty rows well-defined.
        # Their logits stay -inf so their probability mass is exactly zero.
        maximum = logits.amax(-1, keepdim=True).clamp_min(floor)
        weights = (logits - maximum).exp()
        mass = weights.sum(-1, keepdim=True).flatten(2, 3)
        total = (weights @ v).flatten(2, 3)
        maximum = maximum.flatten(2, 3)
        q = q.flatten(2, 3)

        # Keep a numerator and denominator in the same exponential scale.
        # When a tile raises the maximum, rescale all prior contributions.
        # Exclude entire prompt tiles that are too old even for the first
        # private query. A later query can see a shorter tail of the prefix.
        first = 0
        if window_prefix and window is not None:
            first = max(0, history + 1 - window)
            row = torch.arange(time, device=query.device).repeat(branches * groups)
            lower = history + row[:, None] + 1 - window
        for start in range(first, history, tile_size):
            span = slice(start, start + tile_size)
            keys = prefix_key[:, :, span].to(dtype)
            scores = cap(q @ keys.transpose(-1, -2))
            scores = scores.masked_fill(~prefix_mask[:, None, None, span], -torch.inf)
            if window_prefix and window is not None:
                columns = torch.arange(start, start + keys.size(2), device=query.device)
                scores = scores.masked_fill(columns < lower, -torch.inf)
            updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            correction = (maximum - updated).exp()
            weights = (scores - updated).exp()
            mass = mass * correction + weights.sum(-1, keepdim=True)
            total = total * correction + weights @ prefix_value[:, :, span].to(dtype)
            maximum = updated

        # A nonempty softmax has mass >= 1 after max subtraction.
        output = (total / mass.clamp_min(1.)).unflatten(2, (branches, groups, time))
        return output.transpose(1, 2).flatten(2, 3).to(query.dtype)
