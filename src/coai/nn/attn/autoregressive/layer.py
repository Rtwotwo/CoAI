"""Autoregressive self-attention with parallel training and streaming inference.

References:
    Vaswani et al., Attention Is All You Need, sections 3.1 and 3.2.
    https://arxiv.org/abs/1706.03762
    Ainslie et al., GQA. https://arxiv.org/abs/2305.13245
    Su et al., RoFormer. https://arxiv.org/abs/2104.09864
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from .append import AutoregressiveAttention


@dataclass(frozen=True)
class AttentionState:
    """Compact, request-local projections including physical padding columns."""

    key: Tensor
    value: Tensor
    valid: Tensor
    owner: object

    @property
    def length(self) -> int:
        return self.key.size(2)

    def select(self, indices: Tensor) -> "AttentionState":
        """Branch a prompt or reorder the batch after a beam selection."""
        if indices.ndim != 1 or indices.dtype != torch.long or not indices.numel():
            raise ValueError("Expected a nonempty vector of integer row indices")
        index = indices.to(self.key.device)
        return AttentionState(self.key.index_select(0, index), self.value.index_select(0, index),
                              self.valid.index_select(0, index), self.owner)


class AutoregressiveSelfAttention(nn.Module):
    """Project hidden states and expose both factorizations of one causal read.

    Forward processes [batch, time, dim] in parallel for teacher forcing.
    The current input is visible. The language model shifts its targets by
    one position. Step and prefill reuse rotated compact K/V projections.
    Padding advances physical cache length but never the logical RoPE index.
    """

    def __init__(self, dim: int, heads: int, kv_heads: int | None = None, *,
                 base: float = 10000.0, backend="sdpa"):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if min(dim, heads, kv_heads) < 1 or dim % heads or heads % kv_heads:
            raise ValueError("Invalid attention geometry")
        self.width = dim // heads
        if self.width % 2 or not 1 < base < float("inf"):
            raise ValueError("RoPE requires even head width and a finite base above one")
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.value = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.base = base
        self.core = AutoregressiveAttention(backend)
        self._owner = object()

    def _rotate(self, x: Tensor, positions: Tensor) -> Tensor:
        """Rotate adjacent coordinate pairs at per-row absolute positions."""
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        powers = torch.arange(0, self.width, 2, device=x.device, dtype=dtype)
        angle = positions[:, None, :, None].to(dtype) * self.base ** (-powers / self.width)
        c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((c * even - s * odd, c * odd + s * even), -1).flatten(-2)

    def _read(self, x, valid, state, cache_output):
        if x.ndim != 3 or not x.numel() or x.size(-1) != self.query.in_features:
            raise ValueError("Expected a nonempty [batch, time, dim] input")
        if valid is None:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if valid.shape != x.shape[:2] or valid.dtype != torch.bool or valid.device != x.device:
            raise ValueError("Use a boolean validity matrix for the new rows")
        if state is not None:
            if state.owner is not self._owner or state.valid.size(0) != x.size(0):
                raise ValueError("The attention state belongs to a different layer or batch")
            history = torch.cat((state.valid, valid), dim=1)
            cache = LayerCache({"key": state.key, "value": state.value}, state.length)
        else:
            history = valid.clone()
            cache = LayerCache({}, 0) if cache_output else None
        positions = (history.long().cumsum(1) - 1)[:, -x.size(1):].clamp_min(0)
        x = x.masked_fill(~valid[..., None], 0)

        def project(layer):
            return layer(x).unflatten(-1, (-1, self.width)).transpose(1, 2)

        q = self._rotate(project(self.query), positions)
        k = self._rotate(project(self.key), positions)
        v = project(self.value)
        # Invalid queries may attend to themselves. Zero them after the
        # projection to avoid all-masked SDPA rows on older PyTorch releases.
        keep = history[:, None, None, :] | ~valid[:, None, :, None]
        mixed = self.core(q, k, v, cache, mask=keep)
        output = self.output(mixed.transpose(1, 2).flatten(2)).masked_fill(~valid[..., None], 0)
        if not cache_output:
            return output
        return output, AttentionState(cache.current["key"], cache.current["value"], history, self._owner)

    def forward(self, inputs: Tensor, *, valid: Tensor | None = None) -> Tensor:
        """Compute all next-token features in one differentiable pass."""
        return self._read(inputs, valid, None, False)

    def prefill(self, inputs: Tensor, state: AttentionState | None = None, *, valid: Tensor | None = None):
        """Append any number of tokens and return an independent snapshot."""
        return self._read(inputs, valid, state, True)

    def step(self, inputs: Tensor, state: AttentionState | None = None, *, valid: Tensor | None = None):
        """Advance one position. Use prefill to append a longer suffix."""
        if inputs.ndim != 3 or inputs.size(1) != 1:
            raise ValueError("A step consumes exactly one token per row")
        return self.prefill(inputs, state, valid=valid)
