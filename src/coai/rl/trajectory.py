"""Trajectory boundaries and length-sensitive credit in reasoning policies.

Truncated PPO, section 3: https://arxiv.org/abs/2506.15050
VAPO, decoupled and length-adaptive GAE: https://arxiv.org/abs/2504.05118
"""

from typing import NamedTuple

import torch
from torch import Tensor


class TrajectoryTargets(NamedTuple):
    advantages: Tensor
    returns: Tensor
    policy_mask: Tensor
    value_mask: Tensor


@torch.no_grad()
def reasoning_targets(
    rewards: Tensor, values: Tensor, valid: Tensor, finished: Tensor, *,
    gamma=1.0, lam=0.95, adaptive_alpha=None, fresh=None, exclude_tail=0,
) -> TrajectoryTargets:
    """Estimate policy GAE and separate Monte Carlo value targets.

    Partial rows bootstrap with the last observed value per T-PPO. Value
    regression uses finished trajectories only. Optionally use the VAPO
    policy lambda with a zero lower bound for very short sequences.
    """
    if rewards.ndim != 2 or not rewards.numel() or rewards.shape != values.shape or valid.shape != rewards.shape:
        raise ValueError("Expected aligned trajectory matrices")
    if valid.dtype != torch.bool or not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Use nonempty right-padded trajectories")
    if finished.shape != valid.shape[:1] or finished.dtype != torch.bool:
        raise ValueError("Provide one completion flag per row")
    if type(exclude_tail) is not int or exclude_tail < 0 or not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("Invalid tail or discount settings")
    lengths = valid.sum(1)
    if adaptive_alpha is not None:
        if not 0 < adaptive_alpha < float("inf"):
            raise ValueError("Expected a finite positive length scale")
        lam = (1 - 1 / (adaptive_alpha * lengths)).clamp_min(0).to(values.dtype)
    policy = valid.clone()
    if fresh is not None:
        if fresh.shape != valid.shape or fresh.dtype != torch.bool:
            raise ValueError("Expected a boolean mask for newly generated tokens")
        policy &= fresh
    position = torch.arange(valid.size(1), device=valid.device)
    policy &= finished[:, None] | (position < lengths[:, None] - exclude_tail)
    bootstrap = values.gather(1, lengths[:, None] - 1).squeeze(1).masked_fill(finished, 0)
    following, total = bootstrap, bootstrap
    gae = torch.zeros_like(bootstrap)
    advantage, returns = torch.zeros_like(values), torch.zeros_like(values)
    for t in range(values.size(1) - 1, -1, -1):
        live = valid[:, t]
        delta = rewards[:, t] + gamma * following - values[:, t]
        gae = torch.where(live, delta + gamma * lam * gae, 0)
        total = torch.where(live, rewards[:, t] + gamma * total, total)
        following = torch.where(live, values[:, t], following)
        advantage[:, t] = gae
        returns[:, t] = total.masked_fill(~live, 0)
    return TrajectoryTargets(advantage, returns, policy, valid & finished[:, None])
