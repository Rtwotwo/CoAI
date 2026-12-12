"""Reference and optimized dot-product kernels with a shared mask convention."""

from math import sqrt
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

Backend = Literal["sdpa", "eager", "online", "flash"]


def causal_mask(queries: int, keys: int, device: torch.device | str) -> Tensor:
    """Return a lower-right aligned boolean mask for the suffix of a prefix.

    A two-token append to a four-token prefix has shape [2, 6]. The first
    query sees keys 0..4, not just key zero as in an upper-left triangle.
    """
    if not 0 < queries <= keys:
        raise ValueError("Expected a nonempty query suffix of the key sequence")
    columns = torch.arange(keys, device=device)
    return columns[None, :] <= columns[-queries:, None]


def _scores(query: Tensor, key: Tensor, mask: Tensor | None, scale: float) -> Tensor:
    """Promote low precision inputs before forming the reference score matrix."""
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    product = query.to(dtype) @ key.to(dtype).transpose(-1, -2)
    scores = product * scale
    if mask is None:
        return scores
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, -torch.inf)
    if not mask.is_floating_point():
        raise TypeError("Attention masks must be boolean visibility or additive floating bias")
    return scores + mask.to(dtype)


def scaled_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate softmax(Q K^T / sqrt(d)) V and expose the probability matrix.

    Args:
        query: Projected queries [..., target, key_width].
        key: Projected keys [..., source, key_width].
        value: Values [..., source, value_width].
        mask: Broadcastable visibility (True allows) or additive score bias.
        causal: Further restrict visibility to the aligned causal prefix.
        scale: Override the inverse square root of the projected key width.

    Returns:
        Mixed values and pre-dropout probabilities. Fully masked rows yield
        exactly zero probabilities, outputs and score gradients.
    """
    scale = 1 / sqrt(query.size(-1)) if scale is None else scale
    scores = _scores(query, key, mask, scale)
    if causal:
        allowed = causal_mask(query.size(-2), key.size(-2), query.device)
        scores = scores.masked_fill(~allowed, -torch.inf)
    empty = scores.isneginf().all(dim=-1, keepdim=True)
    weights = scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    return (weights @ value.to(weights.dtype)).to(value.dtype), weights


def online_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    *,
    causal: bool = False,
    tile: int = 128,
    scale: float | None = None,
) -> Tensor:
    """Stream both axes in tiles with numerically stable online softmax.

    Each row stores a running maximum, denominator, and unnormalized weighted
    sum. A new maximum rescales both accumulators into identical units. This
    is a differentiable algorithm reference, not a fused backward kernel.
    """
    if tile < 1 or min(query.size(-2), key.size(-2)) < 1:
        raise ValueError("Tile and sequence sizes must be positive")
    offset = key.size(-2) - query.size(-2)
    if causal and offset < 0:
        raise ValueError("Causal keys cannot be shorter than queries")
    scale = query.size(-1) ** -0.5 if scale is None else scale
    if mask is not None:
        mask = mask.expand(*query.shape[:-1], key.size(-2))
    outputs = []
    for start in range(0, query.size(-2), tile):
        rows = query[..., start:start + tile, :]
        dtype = torch.float64 if rows.dtype == torch.float64 else torch.float32
        maximum = rows.new_full((*rows.shape[:-1], 1), -torch.inf, dtype=dtype)
        denominator = torch.zeros_like(maximum)
        numerator = rows.new_zeros((*rows.shape[:-1], value.size(-1)), dtype=dtype)
        stop = offset + start + rows.size(-2) if causal else key.size(-2)
        for left in range(0, stop, tile):
            right = min(left + tile, stop)
            bias = None if mask is None else mask[..., start:start + tile, left:right]
            scores = _scores(rows, key[..., left:right, :], bias, scale)
            if causal:
                positions = torch.arange(rows.size(-2), device=query.device) + offset + start
                columns = torch.arange(left, right, device=query.device)
                scores = scores.masked_fill(columns > positions[:, None], -torch.inf)
            next_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            origin = next_max.masked_fill(next_max.isneginf(), 0)
            correction = (maximum - origin).exp()
            weights = (scores - origin).exp()
            numerator = numerator * correction + weights @ value[..., left:right, :].to(dtype)
            denominator = denominator * correction + weights.sum(-1, keepdim=True)
            maximum = next_max
        outputs.append(numerator / denominator.clamp_min(1))
    return torch.cat(outputs, -2).to(value.dtype)


def attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    backend: Backend = "sdpa",
    causal: bool = False,
    mask: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    """Select an implementation without silently downgrading explicit Flash requests."""
    if backend == "eager":
        return scaled_attention(query, key, value, mask, causal=causal, scale=scale)[0]
    if backend == "online":
        return online_attention(query, key, value, mask, causal=causal, scale=scale)
    if backend not in ("sdpa", "flash"):
        raise ValueError(f"Unknown attention backend: {backend}")
    if causal and (query.size(-2) != key.size(-2) or mask is not None):
        if query.size(-2) != 1 or mask is not None:
            allowed = causal_mask(query.size(-2), key.size(-2), query.device)
            if mask is None:
                mask = allowed
            elif mask.dtype == torch.bool:
                mask = mask & allowed
            else:
                mask = mask.masked_fill(~allowed, -torch.inf)
        causal = False
    if backend == "flash":
        if not query.is_cuda or query.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError("Flash SDPA requires a supported CUDA device and FP16 or BF16")
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, is_causal=causal, scale=scale
            )
    return functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=causal, scale=scale
    )


class MultiHeadAttention(nn.Module):
    """Unpositioned bidirectional, causal or cross-attention with inspectable weights.

    With heads=1 this is a single learned attention head. The optional context
    can have a different feature width, e.g. in an image-to-text connector.
    """

    def __init__(self, dim: int, heads: int = 1, context_dim: int | None = None, bias: bool = False):
        super().__init__()
        if min(dim, heads) < 1 or dim % heads:
            raise ValueError("Heads must divide the model width")
        self.heads = heads
        context_dim = dim if context_dim is None else context_dim
        self.query = nn.Linear(dim, dim, bias=bias)
        self.key = nn.Linear(context_dim, dim, bias=bias)
        self.value = nn.Linear(context_dim, dim, bias=bias)
        self.output = nn.Linear(dim, dim, bias=bias)

    def forward(
        self,
        inputs: Tensor,
        context: Tensor | None = None,
        *,
        mask: Tensor | None = None,
        causal: bool = False,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Use [batch, time, channels] inputs and masks broadcastable to [B, H, T, S]."""
        context = inputs if context is None else context

        def split(projected: Tensor) -> Tensor:
            return projected.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        query = split(self.query(inputs))
        key = split(self.key(context))
        value = split(self.value(context))
        if return_weights:
            mixed, weights = scaled_attention(query, key, value, mask, causal=causal)
        else:
            mixed = attend(query, key, value, mask=mask, causal=causal)
        output = self.output(mixed.transpose(1, 2).flatten(2))
        return (output, weights) if return_weights else output
