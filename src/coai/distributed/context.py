"""Causal context parallelism over equal contiguous sequence shards."""

import torch
import torch.distributed as dist
from torch import Tensor

from ..nn.functional import attend


class _GatherSequence(torch.autograd.Function):
    """Gather historical keys and values, summing read gradients back to each owner."""

    @staticmethod
    def forward(ctx, local, group):
        ctx.group = group
        ctx.size = dist.get_world_size(group)
        ctx.rank = dist.get_rank(group)
        pieces = [torch.empty_like(local) for _ in range(ctx.size)]
        dist.all_gather(pieces, local.contiguous(), group=group)
        return torch.cat(pieces, dim=-2)

    @staticmethod
    def backward(ctx, gradient):
        total = gradient.contiguous().clone()
        dist.all_reduce(total, group=ctx.group)
        return total.chunk(ctx.size, dim=-2)[ctx.rank].contiguous(), None


def context_parallel_attention(
    query: Tensor, key: Tensor, value: Tensor, *, group=None, window: int | None = None,
) -> Tensor:
    """Compute local query rows against globally ordered KV and global causal positions.

    Each rank supplies [batch, heads, local_time, width] projections with
    identical shapes. Losses local to the query shard are summed conceptually.
    The reference gathers KV, so it saves query/score memory but does not have
    the bounded KV working set of a streaming ring kernel.
    """
    if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape:
        raise ValueError("Expected aligned rank-local Q/K/V tensors")
    if not query.size(2) or (window is not None and window < 1):
        raise ValueError("Local length and optional window must be positive")
    local = query.size(-2)
    offset = dist.get_rank(group) * local
    combined = _GatherSequence.apply(torch.stack((key, value)), group)
    left = 0 if window is None else max(0, offset - window + 1)
    keys, values = combined[..., left:offset + local, :].unbind(0)
    positions = torch.arange(offset, offset + local, device=query.device)
    distance = positions[:, None] - torch.arange(left, offset + local, device=query.device)
    visible = distance >= 0
    if window is not None:
        visible &= distance < window
    return attend(query, keys, values, mask=visible)
