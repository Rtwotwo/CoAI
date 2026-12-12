"""Update-indexed learning-rate multipliers for all CoAI optimizers."""

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .factory import build_optimizer

__all__ = ["build_optimizer", "warmup_cosine"]


def warmup_cosine(
    optimizer: Optimizer, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0,
) -> LambdaLR:
    """Schedule update zero through total_steps - 1; call step after each update.

    Linear warmup starts at 1 / warmup_steps. Cosine decay reaches min_ratio
    at the final scheduled update and remains there on subsequent calls.
    """
    if not 0 <= warmup_steps < total_steps or not 0 <= min_ratio <= 1:
        raise ValueError("Invalid warmup length or minimum ratio")

    def multiplier(index: int) -> float:
        if index < warmup_steps:
            return (index + 1) / warmup_steps
        peak = max(0, warmup_steps - 1)
        progress = min(1.0, (index - peak) / max(1, total_steps - 1 - peak))
        return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, multiplier)
