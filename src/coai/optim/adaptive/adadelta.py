"""Adadelta with running estimates of gradient and update energy."""
# AdaDelta reference: https://arxiv.org/abs/1212.5701

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


class Adadelta(_DenseOptimizer):
    """Normalize gradients by their RMS and restore units using prior updates."""

    def __init__(
        self, params: Parameters, lr: float = 1.0, rho: float = 0.9,
        eps: float = 1e-6, weight_decay: float = 0.0,
    ):
        _validate(lr, (rho, rho), weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Update gradient energy before the read and step energy after the read."""
        direction = _coupled(parameter, gradient, group)
        if not state:
            state["grad_square"] = torch.zeros_like(gradient)
            state["delta_square"] = torch.zeros_like(gradient)
        rho, eps = group["rho"], group["eps"]
        grad_square = state["grad_square"].mul_(rho).addcmul_(direction, direction, value=1 - rho)
        delta_square = state["delta_square"]
        update = direction * (delta_square + eps).sqrt() / (grad_square + eps).sqrt()
        delta_square.mul_(rho).addcmul_(update, update, value=1 - rho)
        parameter.add_(update, alpha=-group["lr"])
