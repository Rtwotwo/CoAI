"""Decoupled weight decay without contaminating the gradient moments."""

import math

from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _validate
from .adam import adam_direction


def _adam_update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
    """Shrink the parameter directly before adding the bias-corrected direction."""
    parameter.mul_(1 - group["lr"] * group["weight_decay"])
    adam_direction(parameter, gradient, state, group)


class AdamW(_DenseOptimizer):
    """AdamW with an optional AMSGrad second-moment upper envelope."""

    update = staticmethod(_adam_update)

    def __init__(
        self, params: Parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01, amsgrad: bool = False,
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad,
        ))
