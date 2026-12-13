"""Prompt-local reward baselines for sampled language model responses."""
# GRPO reference: https://arxiv.org/abs/2402.03300

from typing import Literal

import torch
from torch import Tensor

from ..objectives import group_advantages

Baseline = Literal["standardize", "center", "leave_one_out"]


@torch.no_grad()
def relative_advantages(rewards: Tensor, baseline: Baseline = "standardize") -> Tensor:
    """Return one fixed scalar per completion in a rectangular prompt group.

    The leave-one-out baseline excludes the current sample from its own
    reward estimate. The identity (r - mean(r)) * K / (K - 1) computes
    this in linear time without allocating a pairwise reward matrix.
    Centering retains reward scale, while standardization removes it.
    """
    if rewards.ndim != 2 or not rewards.size(0) or rewards.size(1) < 2:
        raise ValueError("Expected at least two completions per prompt")
    if not rewards.isfinite().all():
        raise ValueError("Group rewards must be finite")
    if baseline == "standardize":
        return group_advantages(rewards)
    scores = rewards if rewards.dtype == torch.float64 else rewards.float()
    centered = scores - scores.mean(1, keepdim=True)
    if baseline == "center":
        return centered
    if baseline == "leave_one_out":
        count = scores.size(1)
        return centered * (count / (count - 1))
    raise ValueError(f"Unknown group reward baseline: {baseline}")
