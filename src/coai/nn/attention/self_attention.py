"""Learned projections and output gating shared by independent attention cores."""
# Transformer reference: https://arxiv.org/abs/1706.03762

from typing import Literal

import torch
from torch import Tensor, nn

from ..cache import LayerCache
from ..functional import Backend
from ..layers import RotaryEmbedding, YaRN
from ..paged import PagedLayerCache
from ..position import ALiBi, RelativePositionBias
from .autoregressive import AutoregressiveAttention
from .causal import CausalAttention
from .sparse.dilated import DilatedAttention
from .sparse.pyramid import PyramidAttention
from .sparse.window import SparseAttention

Pattern = Literal[
    "dense", "window", "strided", "sink", "alibi", "nope", "relative", "dilated", "pyramid",
]


class SelfAttention(nn.Module):
    """Causal MHA, GQA or MQA with interchangeable visibility patterns.

    Set kv_heads to heads for MHA, one for MQA, or a divisor for GQA.
    Projection weights are independent of the visibility pattern.
    """

    def __init__(self, dim: int, heads: int, kv_heads: int | None = None, *,
                 pattern: Pattern = "dense", window: int = 128, block_size: int = 64,
                 sinks: int = 0, stride: int = 16, rope_base: float = 10000.0,
                 rope_scale: float = 1.0, rotary_dim: int | None = None,
                 yarn: YaRN | None = None, backend: Backend = "sdpa", qk_norm: bool = False,
                 output_gate: bool = False, dilation_rates: tuple[int, ...] = (1, 2, 4, 8),
                 relative_buckets: int = 32, relative_max_distance: int = 128):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if min(dim, heads, kv_heads) <= 0 or dim % heads or heads % kv_heads:
            raise ValueError("Expected dim divisible by heads and heads divisible by kv_heads")
        if pattern not in ("dense", "window", "strided", "sink", "alibi", "nope",
                           "relative", "dilated", "pyramid"):
            raise ValueError(f"Unknown attention pattern: {pattern}")
        if pattern == "strided" and stride < 1:
            raise ValueError("Invalid attention pattern or landmark stride")
        self.width, self.groups = dim // heads, heads // kv_heads
        if rotary_dim is not None and rotary_dim > self.width:
            raise ValueError("rotary_dim exceeds the head width")
        self.rope = None
        if pattern not in ("alibi", "nope", "relative"):
            self.rope = RotaryEmbedding(self.width if rotary_dim is None else rotary_dim,
                                         rope_base, rope_scale, yarn)
        self.bias = ALiBi(heads) if pattern == "alibi" else None
        if pattern == "relative":
            self.bias = RelativePositionBias(heads, relative_buckets, relative_max_distance)
        self.backend = backend
        self.causal = CausalAttention(backend)
        self.autoregressive = AutoregressiveAttention(backend)
        self.qk_norm = qk_norm
        if backend == "flash" and pattern not in ("dense", "nope"):
            raise ValueError("Explicit Flash SDPA is reserved for dense attention")
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.value = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False) if output_gate else None
        self.sparse = None
        if pattern == "dilated":
            self.sparse = DilatedAttention(window, dilation_rates, block_size=block_size, backend=backend)
        elif pattern == "pyramid":
            self.sparse = PyramidAttention(window, backend=backend)
        elif pattern in ("window", "strided", "sink"):
            self.sparse = SparseAttention(
                window, block_size, sinks, stride if pattern == "strided" else 0,
                sink_heads=heads if pattern == "sink" else None, backend=backend,
            )

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Map [batch, time, dim] to an attention update of the same shape."""
        def split_heads(projected: Tensor) -> Tensor:
            return projected.unflatten(-1, (-1, self.width)).transpose(1, 2)

        offset = cache.offset if cache is not None else 0
        query = split_heads(self.query(inputs))
        key = split_heads(self.key(inputs))
        if self.qk_norm:
            query = query * torch.rsqrt(query.float().square().mean(-1, True) + 1e-6).to(query.dtype)
            key = key * torch.rsqrt(key.float().square().mean(-1, True) + 1e-6).to(key.dtype)
        if self.rope is not None:
            query, key = self.rope(query, offset), self.rope(key, offset)
        value = split_heads(self.value(inputs))
        if self.sparse is not None:
            if isinstance(cache, PagedLayerCache):
                raise ValueError("Sparse attention owns its own cache layout")
            context = self.sparse(query, key, value, cache=cache, groups=self.groups)
        elif cache is not None:
            context = self.autoregressive(query, key, value, cache, bias=self.bias)
        else:
            mask = None
            if self.bias is not None:
                mask = self.bias(query.size(-2), key.size(-2), dtype=query.dtype)
            context = self.causal(query, key, value, mask=mask)
        mixed = context.transpose(1, 2).flatten(2)
        if self.gate is not None:
            mixed = mixed * self.gate(inputs).sigmoid()
        return self.output(mixed)
