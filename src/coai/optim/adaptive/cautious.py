"""Elementwise sign agreement for decoupled adaptive momentum."""
# Cautious AdamW reference: https://arxiv.org/abs/2411.16085

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer


class CautiousAdamW(_DenseOptimizer):
    """Mask parameter updates when momentum opposes the current gradient.

    Both moments observe every dense gradient. Masking only the final step
    preserves the optimizer history and allows coordinates to become active
    again on later steps. Mask normalization is local to each parameter.
    """

    def __init__(
        self, params: Parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01, mask_eps: float = 1e-3,
    ):
        if not math.isfinite(mask_eps) or mask_eps <= 0:
            raise ValueError("Expected positive finite mask regularization")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, mask_eps=mask_eps,
        ))

    def add_param_group(self, param_group):
        epsilon = param_group.get("mask_eps", self.defaults["mask_eps"])
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid mask regularization")
        super().add_param_group(param_group)

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        if not state:
            state["step"] = 0
            state["first"] = torch.zeros_like(gradient)
            state["second"] = torch.zeros_like(gradient)
        state["step"] += 1
        step = state["step"]
        b1, b2 = group["betas"]
        mean = state["first"].lerp_(gradient, 1 - b1)
        square = state["second"].lerp_(gradient.square(), 1 - b2)
        mask = (mean.sign() * gradient.sign() > 0).to(gradient.dtype)
        mask = mask / (mask.mean() + group["mask_eps"])
        denominator = (square / (1 - b2 ** step)).sqrt().add_(group["eps"])
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.addcdiv_(mean * mask, denominator, value=-group["lr"] / (1 - b1 ** step))
