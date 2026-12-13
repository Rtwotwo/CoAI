"""RMS normalization with optional centering and post-normalization momentum."""
# RMSprop reference: https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


class RMSprop(_DenseOptimizer):
    """Maintain an exponentially weighted diagonal estimate of gradient energy.

    With centering enabled, subtract the square of the mean gradient before
    taking the square root. Momentum accumulates normalized directions.
    """

    def __init__(
        self, params: Parameters, lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8,
        weight_decay: float = 0.0, momentum: float = 0.0, centered: bool = False,
    ):
        _validate(lr, (alpha, momentum), weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay,
            momentum=momentum, centered=centered,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Put epsilon outside the root and keep running averages unmodified by scaling."""
        direction = _coupled(parameter, gradient, group)
        if "square" not in state:
            state["square"] = torch.zeros_like(gradient)
        alpha = group["alpha"]
        variance = state["square"].mul_(alpha).addcmul_(direction, direction, value=1 - alpha)
        if group["centered"]:
            if "mean" not in state:
                state["mean"] = torch.zeros_like(gradient)
            mean = state["mean"].lerp_(direction, 1 - alpha)
            variance = (variance - mean.square()).clamp_min_(0)
        update = direction / variance.sqrt().add_(group["eps"])
        if group["momentum"]:
            if "velocity" not in state:
                state["velocity"] = torch.zeros_like(gradient)
            update = state["velocity"].mul_(group["momentum"]).add_(update)
        parameter.add_(update, alpha=-group["lr"])
