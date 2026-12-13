"""Cumulative diagonal preconditioning with a per-parameter learning-rate clock."""
# AdaGrad reference: https://jmlr.org/papers/v12/duchi11a.html

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


class Adagrad(_DenseOptimizer):
    """Scale each component by all squared gradients observed for that component."""

    def __init__(
        self, params: Parameters, lr: float = 1e-2, lr_decay: float = 0.0,
        weight_decay: float = 0.0, initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ):
        _validate(lr, (0., 0.), weight_decay)
        if not all(math.isfinite(x) and x >= 0 for x in (lr_decay, initial_accumulator_value)):
            raise ValueError("Learning-rate decay and the initial accumulator must be nonnegative")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, lr_decay=lr_decay, weight_decay=weight_decay,
            initial_accumulator_value=initial_accumulator_value, eps=eps,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Use the original learning rate for the first observed gradient."""
        direction = _coupled(parameter, gradient, group)
        if not state:
            state["step"] = 0
            state["sum"] = torch.full_like(gradient, group["initial_accumulator_value"])
        rate = group["lr"] / (1 + state["step"] * group["lr_decay"])
        state["step"] += 1
        total = state["sum"].addcmul_(direction, direction)
        parameter.addcdiv_(direction, total.sqrt().add_(group["eps"]), value=-rate)
