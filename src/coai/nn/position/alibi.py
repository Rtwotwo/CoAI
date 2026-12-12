"""Relative position biases for right-aligned autoregressive queries."""

import math

import torch
from torch import Tensor, nn


def alibi_slopes(heads: int) -> Tensor:
    """Construct geometric head slopes, including the interleaved extra heads.

    For a non-power-of-two head count, generate the largest power-of-two
    prefix first. Fill the remainder from the odd powers of the denser grid.
    """
    if heads < 1:
        raise ValueError("ALiBi requires a positive number of heads")
    base = 1 << (heads.bit_length() - 1)
    exponents = torch.arange(1, base + 1, dtype=torch.float32) / base
    if heads > base:
        extra = torch.arange(1, 2 * (heads - base), 2, dtype=torch.float32)
        exponents = torch.cat((exponents, extra / (2 * base)))
    return torch.exp2(-8.0 * exponents)


class ALiBi(nn.Module):
    """Head-specific linear recency penalties with a causal visibility boundary.

    The implementation constructs the bias for a suffix only. A one-token
    decode therefore needs heads * keys bias entries, not heads * keys^2.
    """

    def __init__(self, heads: int):
        super().__init__()
        self.register_buffer("slopes", alibi_slopes(heads), persistent=False)

    def forward(self, queries: int, keys: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
        """Create an additive [1, heads, queries, keys] mask with blocked future keys."""
        if not 0 < queries <= keys:
            raise ValueError("Expected query positions to be a nonempty suffix")
        columns = torch.arange(keys, device=self.slopes.device)
        distance = columns[-queries:, None] - columns
        bias = -self.slopes.float()[:, None, None] * distance.float()
        return bias.masked_fill(distance < 0, -math.inf).unsqueeze(0).to(dtype)
