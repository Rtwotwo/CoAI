"""Matrix momentum and Newton-Schulz orthogonalization."""
# Muon reference: https://github.com/KellerJordan/Muon

import math

import torch
from torch import Tensor

from ..adaptive.adamw import _adam_update
from ..base import Parameters, _DenseOptimizer, _moment_dtype, _validate


def orthogonalize(matrix: Tensor, steps: int = 5) -> Tensor:
    """Approximate a rectangular polar factor with a quintic Newton-Schulz iteration.

    Place the smaller dimension first to minimize the temporary Gram matrix.
    The input is never mutated. The finite iteration is an approximation and
    does not guarantee exactly unit singular values.
    """
    if matrix.ndim != 2 or steps < 1:
        raise ValueError("Expected a matrix and positive iteration count")
    transposed = matrix.size(0) > matrix.size(1)
    work = matrix.to(_moment_dtype(matrix))
    if transposed:
        work = work.transpose(0, 1)
    work = work / work.norm().clamp_min(1e-7)
    for _ in range(steps):
        gram = work @ work.transpose(0, 1)
        polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
        work = 3.4445 * work + polynomial @ work
    return work.transpose(0, 1) if transposed else work


class Muon(_DenseOptimizer):
    """Matrix momentum with orthogonalized updates and optional AdamW groups.

    Plain parameter iterables must contain matrices only. Use build_optimizer
    to place embeddings, output heads, scalars and vectors in AdamW groups.
    """

    def __init__(
        self, params: Parameters, lr: float = 0.02, momentum: float = 0.95,
        steps: int = 5, weight_decay: float = 0.01, nesterov: bool = True,
        betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
    ):
        _validate(lr, betas, weight_decay)
        if not 0 <= momentum < 1 or steps < 1 or eps <= 0:
            raise ValueError("Invalid momentum, iteration count or epsilon")
        super().__init__(params, dict(
            lr=lr, momentum=momentum, steps=steps, weight_decay=weight_decay,
            nesterov=nesterov, matrix=True, betas=betas, eps=eps,
        ))
        for group in self.param_groups:
            if group["matrix"] and any(parameter.ndim != 2 for parameter in group["params"]):
                raise ValueError("Non-matrix Muon parameters require a matrix=False group")

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Apply an aspect-ratio adjusted matrix step or the configured AdamW fallback."""
        if not group["matrix"]:
            _adam_update(parameter, gradient, state, group)
            return
        if not state:
            state["momentum"] = torch.zeros_like(gradient)
        factor = 1 - group["momentum"]
        velocity = state["momentum"].lerp_(gradient, factor)
        direction = gradient.lerp(velocity, group["momentum"]) if group["nesterov"] else velocity
        update = orthogonalize(direction, group["steps"])
        adjustment = math.sqrt(max(1, parameter.size(0) / parameter.size(1)))
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.add_(update, alpha=-group["lr"] * adjustment)
