"""Learned causal relative position biases with logarithmic distance buckets."""

import math

import torch
from torch import Tensor, nn


def relative_position_bucket(distance: Tensor, buckets: int = 32, max_distance: int = 128) -> Tensor:
    """Map nonnegative integer lags to T5-style unidirectional buckets.

    The lower half of the table represents exact lags. Above that boundary
    the bucket index grows with log(distance). Every lag at or beyond the
    configured maximum maps to the final bucket. Future keys are mapped to
    bucket zero here and excluded separately by the causal visibility mask.
    """
    if buckets < 2 or max_distance <= buckets // 2:
        raise ValueError("Expected at least two buckets and a nonempty logarithmic range")
    if distance.is_floating_point() or distance.is_complex() or distance.dtype == torch.bool:
        raise TypeError("Relative positions must be integer offsets")
    exact = buckets // 2
    distance = distance.long().clamp_min(0)
    fraction = torch.log(distance.clamp_min(exact).float() / exact) / math.log(max_distance / exact)
    coarse = exact + (fraction * (buckets - exact)).long()
    return torch.where(distance < exact, distance, coarse.clamp_max(buckets - 1))


class RelativePositionBias(nn.Module):
    """Learn a separate score offset per distance bucket and query head.

    For incremental decoding, queries always refer to the last Q positions
    of the K keys. Only Q by K coordinates are materialized. The bias table
    is independent of the input token IDs and the KV projection head count.
    """

    def __init__(self, heads: int, buckets: int = 32, max_distance: int = 128):
        super().__init__()
        if heads < 1 or buckets < 2 or max_distance <= buckets // 2:
            raise ValueError("Invalid head count or relative distance geometry")
        self.buckets, self.max_distance = buckets, max_distance
        self.table = nn.Embedding(buckets, heads)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, queries: int, keys: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
        """Return [1, heads, queries, keys] scores with causal -infinity entries."""
        if not 0 < queries <= keys:
            raise ValueError("Queries must be a nonempty suffix of the keys")
        positions = torch.arange(keys, device=self.table.weight.device)
        distance = positions[-queries:, None] - positions
        indices = relative_position_bucket(distance, self.buckets, self.max_distance)
        scores = self.table(indices).permute(2, 0, 1).unsqueeze(0).to(dtype)
        return scores.masked_fill(distance < 0, -torch.inf)
