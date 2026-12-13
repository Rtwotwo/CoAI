"""Nesterov Adam with time-dependent look-ahead momentum."""
# NAdam reference: https://docs.pytorch.org/docs/stable/generated/torch.optim.NAdam.html

import math

from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate
from .adam import moments


class NAdam(_DenseOptimizer):
    """Blend the current gradient and moving average with distinct bias corrections."""

    def __init__(
        self, params: Parameters, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.0, momentum_decay: float = 0.004,
        decoupled_weight_decay: bool = False,
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0 or not math.isfinite(momentum_decay) or momentum_decay < 0:
            raise ValueError("Invalid stability constant or momentum schedule")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum_decay=momentum_decay,
            decoupled_weight_decay=decoupled_weight_decay,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Save the schedule product through step t, excluding the look-ahead factor."""
        if group["decoupled_weight_decay"]:
            parameter.mul_(1 - group["lr"] * group["weight_decay"])
        else:
            gradient = _coupled(parameter, gradient, group)
        first, second, step = moments(gradient, state, group)
        beta1, beta2 = group["betas"]
        decay = group["momentum_decay"]
        now = beta1 * (1 - 0.5 * 0.96 ** (step * decay))
        future = beta1 * (1 - 0.5 * 0.96 ** ((step + 1) * decay))
        product = state["product"] = state.get("product", 1.0) * now
        denominator = second.div(1 - beta2 ** step).sqrt_().add_(group["eps"])
        scale = -group["lr"]
        parameter.addcdiv_(gradient, denominator, value=scale * (1 - now) / (1 - product))
        parameter.addcdiv_(first, denominator, value=scale * future / (1 - product * future))
