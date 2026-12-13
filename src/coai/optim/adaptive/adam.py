"""Bias-corrected exponential moments with coupled L2 regularization."""
# Adam reference: https://arxiv.org/abs/1412.6980

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


def moments(gradient: Tensor, state: dict, group: dict) -> tuple[Tensor, Tensor, int]:
    """Update moments and the clock only when a gradient was supplied."""
    if "step" not in state:
        state["step"] = 0
        state["first"] = torch.zeros_like(gradient)
        state["second"] = torch.zeros_like(gradient)
    state["step"] += 1
    beta1, beta2 = group["betas"]
    first = state["first"].lerp_(gradient, 1 - beta1)
    second = state["second"].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
    return first, second, state["step"]


def adam_direction(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
    """Apply the common Adam direction, optionally using an AMSGrad maximum.

    The maximum is taken over uncorrected second moments. Never overwrite
    the raw exponential average with that maximum because the next update
    must use the average from the preceding step.
    """
    first, second, step = moments(gradient, state, group)
    if group.get("amsgrad", False):
        if "maximum" not in state:
            state["maximum"] = torch.zeros_like(second)
        second = torch.maximum(state["maximum"], second, out=state["maximum"])
    beta1, beta2 = group["betas"]
    denominator = second.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
    parameter.addcdiv_(first, denominator, value=-group["lr"] / (1 - beta1 ** step))


class Adam(_DenseOptimizer):
    """Include the L2 gradient in both moment estimates before normalization."""

    def __init__(
        self, params: Parameters, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.0, amsgrad: bool = False,
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Pass the regularized gradient to the shared moment implementation."""
        adam_direction(parameter, _coupled(parameter, gradient, group), state, group)
