"""Encoder attention following BERT and ModernBERT.

References:
    https://arxiv.org/abs/1810.04805
    https://arxiv.org/abs/2412.13663 (alternating local/global layers)
"""

import torch
from torch import Tensor, nn

from ..heads import grouped_attention


def bidirectional_mask(valid: Tensor, *, radius: int | None = None, documents: Tensor | None = None):
    """Return [B, 1, T, T] visibility. Reusing a label never rejoins split runs."""
    if valid.ndim != 2 or not valid.numel() or valid.dtype != torch.bool:
        raise ValueError("Expected boolean [batch, time] validity")
    allowed = valid[:, :, None] & valid[:, None, :]
    if radius is not None:
        if type(radius) is not int or radius < 0:
            raise ValueError("Expected a nonnegative local radius")
        index = torch.arange(valid.size(1), device=valid.device)
        allowed &= (index[:, None] - index).abs() <= radius
    if documents is not None:
        if documents.shape != valid.shape or documents.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer document label per position")
        labels = documents.masked_fill(~valid, -1)
        boundaries = torch.ones_like(labels, dtype=torch.bool)
        boundaries[:, 1:] = labels[:, 1:] != labels[:, :-1]
        run = boundaries.cumsum(1)
        allowed &= (run[:, :, None] == run[:, None, :]) & (labels[:, :, None] >= 0)
    return allowed[:, None]


class BidirectionalAttention(nn.Module):
    """Read both sides within each document. No causal cache can be reused."""

    def __init__(self, radius: int | None = None, *, backend="sdpa"):
        super().__init__()
        self.radius = radius
        self.backend = backend

    def forward(self, query: Tensor, key: Tensor, value: Tensor, *, valid=None, documents=None):
        if query.ndim != 4 or key.ndim != 4 or query.size(2) != key.size(2):
            raise ValueError("The encoder requires matching query and key lengths")
        if valid is None and documents is None and self.radius is None:
            return grouped_attention(query, key, value, backend=self.backend)
        shape = (query.size(0), query.size(2))
        if valid is None:
            valid = torch.ones(shape, device=query.device, dtype=torch.bool)
        if valid.shape != shape:
            raise ValueError("Validity must match the projected batch")
        keep = bidirectional_mask(valid, radius=self.radius, documents=documents)
        empty = ~keep.any(-1, keepdim=True)
        result = grouped_attention(query, key, value, mask=keep | empty, backend=self.backend)
        return result.masked_fill(empty, 0)
