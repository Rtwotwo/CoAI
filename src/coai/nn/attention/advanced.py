"""Alternative causal mixers sharing rotary coordinates and request-local caches."""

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


class NativeSparseAttention(nn.Module):
    """Three-branch causal sparse attention with content-dependent branch gates.

    This reference uses disjoint blocks and one shared KV head. Queries attend
    to compressed block summaries, a subset of their original tokens, and
    the uncompressed local suffix. Importance is obtained by averaging the
    compression probabilities across query heads. The compressed branch
    remains differentiable even though block selection is discrete.
    """

    def __init__(
        self, dim: int, heads: int, window: int, block_size: int, top_k: int, *,
        base: float = 10000.0, scale: float = 1.0, yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads, window, block_size, top_k) < 1 or dim % heads:
            raise ValueError("Invalid native sparse attention layout")
        self.heads, self.width = heads, dim // heads
        self.window, self.size, self.top_k = window, block_size, top_k
        self.query = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * self.width, bias=False)
        self.pool = nn.Linear(dim, 2, bias=False)
        self.gates = nn.Linear(dim, 3 * heads)
        self.rope = RotaryEmbedding(self.width, base, scale, yarn)
        self.output = nn.Linear(dim, dim, bias=False)

    def _compress(self, memory: Tensor, logits: Tensor) -> Tensor:
        """Pool key and value channels separately, omitting the incomplete final block."""
        blocks = memory.size(1) // self.size
        length = blocks * self.size
        chunks = memory[:, :length].reshape(memory.size(0), blocks, self.size, 2, self.width)
        scores = logits[:, :length].reshape(memory.size(0), blocks, self.size, 2)
        weights = scores.float().softmax(2).to(memory.dtype)
        return (chunks * weights.unsqueeze(-1)).sum(2).flatten(-2)

    def _historical(
        self, query: Tensor, summaries: Tensor, memory: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Use shared top blocks to gather a bounded number of historical tokens."""
        keys, values = summaries.chunk(2, -1)
        scores = query @ keys[:, None].transpose(-2, -1) * self.width ** -0.5
        probabilities = scores.float().softmax(-1)
        compressed = probabilities.to(values.dtype) @ values[:, None]
        importance = probabilities.mean(1).squeeze(1)
        chosen = importance.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        offsets = torch.arange(self.size, device=query.device)
        positions = (chosen.unsqueeze(-1) * self.size + offsets).flatten(1)
        rows = torch.arange(query.size(0), device=query.device)[:, None]
        selected = memory[rows, positions].unsqueeze(1)
        selected_keys, selected_values = selected.chunk(2, -1)
        return compressed, attend(query, selected_keys, selected_values)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Fuse the local, compressed and selected outputs without future-token leakage."""
        offset = 0 if cache is None else cache.offset
        query = self.query(inputs).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        query = self.rope(query, offset)
        key, value = self.kv(inputs).chunk(2, -1)
        memory = torch.cat((self.rope(key, offset), value), -1)
        logits = self.pool(inputs)
        if cache is not None:
            memory = cache.append("memory", memory)
            logits = cache.append("pool", logits)
        summaries = self._compress(memory, logits)
        gates = self.gates(inputs).unflatten(-1, (self.heads, 3)).transpose(1, 2).sigmoid()
        outputs = []
        for step in range(inputs.size(1)):
            end = step + offset + 1
            count = max(0, end - self.window) // self.size
            rows = query[:, :, step:step + 1]
            keys, values = memory[:, None, count * self.size:end].chunk(2, -1)
            coefficients = gates[:, :, step:step + 1]
            mixed = coefficients[..., :1] * attend(rows, keys, values)
            if count:
                compressed, selected = self._historical(rows, summaries[:, :count], memory)
                mixed = mixed + coefficients[..., 1:2] * compressed + coefficients[..., 2:] * selected
            outputs.append(mixed)
        return self.output(torch.cat(outputs, dim=2).transpose(1, 2).flatten(2))
