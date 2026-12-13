"""Fixed-state alternatives to storing historical key-value sequences."""
# Linear reference: https://arxiv.org/abs/2006.16236

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ...cache import LayerCache
from ...layers import RMSNorm, RotaryEmbedding, YaRN
from .scans import linear_attention

MemoryPattern = Literal["linear", "gla", "retention"]


class LinearAttention(nn.Module):
    """Feature-kernel, gated linear or multi-scale retention mixing.

    The feature-kernel path uses positive ELU features with a recurrent
    normalizer. GLA learns a diagonal key decay per token. Retention instead
    uses fixed per-head time scales and relative rotary phase. The latter two
    paths normalize the read per head and learn an output gate.
    """

    def __init__(
        self, dim: int, heads: int, mode: MemoryPattern = "linear", *,
        chunk_size: int = 32, base: float = 10000.0, scale: float = 1.0,
        yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads, chunk_size) < 1 or dim % heads:
            raise ValueError("Invalid linear attention geometry")
        if mode not in ("linear", "gla", "retention"):
            raise ValueError(f"Unknown linear memory rule: {mode}")
        self.mode, self.heads, self.width = mode, heads, dim // heads
        self.chunk_size = chunk_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        if mode == "gla":
            rank = max(1, dim // 8)
            self.forget = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim))
        if mode == "retention":
            self.rope = RotaryEmbedding(self.width, base, scale, yarn)
            self.register_buffer("bands", torch.arange(heads), persistent=False)
        if mode != "linear":
            self.norm = RMSNorm(self.width)
            self.gate = nn.Linear(dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Read and update one matrix per batch item and head, independent of prefix length."""
        projected = self.qkv(inputs).unflatten(-1, (3, self.heads, self.width))
        query, key, value = projected.unbind(2)
        decay = None
        if self.mode == "linear":
            query = functional.elu(query.float()) + 1
            key = functional.elu(key.float()) + 1
        elif self.mode == "gla":
            gates = self.forget(inputs).unflatten(-1, (self.heads, self.width))
            decay = (functional.logsigmoid(gates.float()) / 16).exp()
            query = query * self.width ** -0.5
        else:
            offset = 0 if cache is None else cache.offset
            query = self.rope(query.transpose(1, 2), offset).transpose(1, 2) * self.width ** -0.5
            key = self.rope(key.transpose(1, 2), offset).transpose(1, 2)
            rates = 1 - torch.exp2(-5.0 - self.bands.float())
            decay = rates.view(1, 1, -1, 1).expand(*query.shape[:-1], 1)
        initial = None if cache is None else cache.previous.get("memory")
        result, memory = linear_attention(
            query, key, value, decay=decay, memory=initial,
            normalize=self.mode == "linear", chunk_size=self.chunk_size,
        )
        if cache is not None:
            cache.current["memory"] = memory
        if self.mode != "linear":
            result = self.norm(result).flatten(2) * functional.silu(self.gate(inputs))
        else:
            result = result.flatten(2)
        return self.output(result)
