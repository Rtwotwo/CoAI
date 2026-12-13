"""Adaptive infinity-norm scaling with one decaying maximum per component."""
# AdaMax reference: https://arxiv.org/abs/1412.6980

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


class Adamax(_DenseOptimizer):
    """Track the maximum of decayed past magnitudes and the current magnitude."""

    def __init__(
        self, params: Parameters, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.0,
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Correct only the first moment. The infinity norm has no mean bias."""
        direction = _coupled(parameter, gradient, group)
        if not state:
            state.update(step=0, first=torch.zeros_like(gradient), infinity=torch.zeros_like(gradient))
        state["step"] += 1
        beta1, beta2 = group["betas"]
        mean = state["first"].lerp_(direction, 1 - beta1)
        peak = state["infinity"].mul_(beta2)
        torch.maximum(peak, direction.abs().add_(group["eps"]), out=peak)
        parameter.addcdiv_(mean, peak, value=-group["lr"] / (1 - beta1 ** state["step"]))
