"""Bahdanau alignment between decoder queries and a variable-length source."""
# Additive reference: https://arxiv.org/abs/1409.0473

import torch
from torch import Tensor, nn


class AdditiveAttention(nn.Module):
    """Compute learned additive energies and return both context and alignment.

    Query, key and value widths are independent. A boolean keep mask may be
    shared across queries [B, S] or specified per query [B, T, S]. Empty
    rows are explicitly zero, including their gradient. Tiling along queries
    bounds the temporary four-dimensional energy tensor during inference.
    """

    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int):
        super().__init__()
        if min(query_dim, key_dim, hidden_dim) <= 0:
            raise ValueError("Projection widths must be positive")
        self.query = nn.Linear(query_dim, hidden_dim, bias=False)
        self.key = nn.Linear(key_dim, hidden_dim, bias=False)
        self.energy = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor | None = None,
        *, keep: Tensor | None = None, tile: int = 64,
    ) -> tuple[Tensor, Tensor]:
        value = key if value is None else value
        if any(x.ndim != 3 or not x.numel() for x in (query, key, value)):
            raise ValueError("Expected nonempty batch-major sequences")
        b, length = query.shape[:2]
        source = key.size(1)
        if b != key.size(0) or value.shape[:2] != (b, source) or type(tile) is not int or tile < 1:
            raise ValueError("Invalid batch, source length or tile size")
        if keep is not None:
            if keep.shape == (b, source):
                keep = keep[:, None].expand(b, length, source)
            if keep.dtype != torch.bool or keep.shape != (b, length, source):
                raise ValueError("Expected a boolean source or alignment mask")
        keys = self.key(key)[:, None]
        rows = []
        for start in range(0, length, tile):
            q = self.query(query[:, start:start + tile])
            scores = self.energy(torch.tanh(q[:, :, None] + keys)).squeeze(-1)
            if scores.element_size() < 4:
                scores = scores.float()
            if keep is None:
                weights = scores.softmax(-1)
            else:
                valid = keep[:, start:start + tile]
                scores = scores.masked_fill(~valid, -torch.inf)
                scores = scores.masked_fill(~valid.any(-1, keepdim=True), 0)
                weights = scores.softmax(-1).masked_fill(~valid, 0)
            rows.append(weights)
        alignment = torch.cat(rows, dim=1)
        return torch.bmm(alignment.to(value.dtype), value), alignment
