"""Sign updates from interpolated first moments."""
# Lion reference: https://arxiv.org/abs/2302.06675

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _validate


class Lion(_DenseOptimizer):
    """Sign descent with separate interpolation rates for the update and momentum."""

    def __init__(
        self, params: Parameters, lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
    ):
        _validate(lr, betas, weight_decay)
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Form the sign from old momentum before updating that momentum in place."""
        if not state:
            state["momentum"] = torch.zeros_like(gradient)
        beta1, beta2 = group["betas"]
        momentum = state["momentum"]
        direction = momentum.lerp(gradient, 1 - beta1).sign_()
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.add_(direction, alpha=-group["lr"])
        momentum.lerp_(gradient, 1 - beta2)
