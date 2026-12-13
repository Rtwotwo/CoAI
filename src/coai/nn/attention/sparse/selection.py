"""Differentiable routing logits and deterministic ranking of completed history."""
# Related block selection in https://arxiv.org/abs/2502.11089

import torch
from torch import Tensor


def rank_history(probe: Tensor, addresses: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    """Rank visible units with earlier units winning exact ties.

    Return integer choices and the corresponding differentiable score bias.
    An empty prefix produces two empty matrices without a special sentinel.
    """
    if probe.ndim != 2 or addresses.ndim != 3 or top_k < 1:
        raise ValueError("Expected a query matrix, address sequence and positive top-k")
    if (addresses.size(0), addresses.size(2)) != probe.shape:
        raise ValueError("Probe and address axes disagree")
    scores = (probe[:, None] * addresses).sum(-1).float() * probe.size(-1) ** -0.5
    indices = scores.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
    return indices, scores.gather(1, indices)


def gather_units(memory: Tensor, indices: Tensor) -> Tensor:
    """Read raw token rows or one pooled row per selected block."""
    rows = torch.arange(memory.size(0), device=memory.device)[:, None]
    return memory[rows, indices]


def gather_blocks(
    memory: Tensor, indices: Tensor, bias: Tensor, block_size: int,
) -> tuple[Tensor, Tensor]:
    """Expand unit IDs into individual rows and broadcast scores over their members."""
    offsets = torch.arange(block_size, device=memory.device)
    positions = (indices[..., None] * block_size + offsets).flatten(1)
    return gather_units(memory, positions), bias.repeat_interleave(block_size, dim=1)
