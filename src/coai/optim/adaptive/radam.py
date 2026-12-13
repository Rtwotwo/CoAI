"""Rectified Adam with a momentum-only startup period."""
# RAdam reference: https://arxiv.org/abs/1908.03265

import math

from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate
from .adam import moments


class RAdam(_DenseOptimizer):
    """Delay adaptive normalization until the second moment has enough history."""

    def __init__(
        self, params: Parameters, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.0, decoupled_weight_decay: bool = False,
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            decoupled_weight_decay=decoupled_weight_decay,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Rectify variance only when the effective sample size exceeds five."""
        if group["decoupled_weight_decay"]:
            parameter.mul_(1 - group["lr"] * group["weight_decay"])
        else:
            gradient = _coupled(parameter, gradient, group)
        first, second, step = moments(gradient, state, group)
        b1, b2 = group["betas"]
        rate = group["lr"] / (1 - b1 ** step)
        limit = 2 / (1 - b2) - 1
        power = b2 ** step
        samples = limit - 2 * step * power / (1 - power)
        if samples <= 5:
            parameter.add_(first, alpha=-rate)
            return
        rectification = math.sqrt(
            (samples - 4) * (samples - 2) * limit / ((limit - 4) * (limit - 2) * samples)
        )
        denominator = second.sqrt().add_(group["eps"])
        parameter.addcdiv_(first, denominator, value=-rate * rectification * math.sqrt(1 - power))
