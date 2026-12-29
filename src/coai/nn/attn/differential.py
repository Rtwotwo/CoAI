"""Differential attention with two normalized score maps per head."""
# Differential Transformer reference: https://arxiv.org/abs/2410.05258

import math

import torch
from torch import Tensor, nn

from ..cache import LayerCache
from ..functional import attend
from ..layers import RMSNorm, RotaryEmbedding, YaRN


class DifferentialAttention(nn.Module):
    """Subtract two normalized attention maps before per-head normalization.

    Each head owns two half-width query/key spaces but shares full-width
    values. The scalar mixing coefficient is learned from two inner products
    and a depth-dependent offset. No quadratic probability matrix is saved
    explicitly when the underlying SDPA implementation supports fusion.
    """

    def __init__(
        self, dim: int, heads: int, depth: int = 0, *, base: float = 10000.0,
        scale: float = 1.0, yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads) < 1 or dim % (4 * heads) or depth < 0:
            raise ValueError("Differential attention requires head width divisible by four")
        self.width = dim // heads
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.width // 2, base, scale, yarn)
        self.norm = RMSNorm(self.width)
        self.coefficients = nn.Parameter(torch.empty(2, 2, self.width // 2))
        nn.init.normal_(self.coefficients, std=0.1)
        self.initial = 0.8 - 0.6 * math.exp(-0.3 * depth)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Combine independent positive and negative softmax signals over the same values."""
        offset = 0 if cache is None else cache.offset
        projected = self.qkv(inputs).unflatten(-1, (3, self.heads, self.width))
        query, key, value = projected.transpose(1, 3).unbind(2)
        queries = [self.rope(part, offset) for part in query.chunk(2, -1)]
        keys = [self.rope(part, offset) for part in key.chunk(2, -1)]
        if cache is not None:
            keys = [cache.append(f"key{index}", part, 2) for index, part in enumerate(keys)]
            value = cache.append("value", value, 2)
        positive, negative = (
            attend(probe, address, value, causal=True) for probe, address in zip(queries, keys)
        )
        scores = self.coefficients.float().prod(dim=1).sum(-1).exp()
        coefficient = scores[0] - scores[1] + self.initial
        mixed = self.norm(positive - coefficient.to(negative.dtype) * negative)
        return self.output((1 - self.initial) * mixed.transpose(1, 2).flatten(2))
