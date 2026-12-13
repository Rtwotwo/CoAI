"""Adafactor with factorized second moments and update RMS clipping."""
# Adafactor reference: https://arxiv.org/abs/1804.04235

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer


class Adafactor(_DenseOptimizer):
    """Use row and column second moments instead of a full matrix accumulator.

    The last two axes are factored independently for each leading index.
    Scalars and vectors use a conventional full second moment. Learning
    rates are external by default so an ordinary PyTorch scheduler can own
    warmup and decay. Optional parameter-relative scaling multiplies the
    configured rate by the current parameter RMS with a small floor.
    """

    def __init__(
        self, params: Parameters, lr: float = 1e-3, *,
        decay: float = 0.8, clip_threshold: float = 1.0, eps: float = 1e-30,
        relative_scale: bool = False, scale_floor: float = 1e-3,
        weight_decay: float = 0.0,
    ):
        if not all(math.isfinite(item) for item in (lr, decay, clip_threshold, eps, scale_floor, weight_decay)):
            raise ValueError("Optimizer options must be finite")
        if not 0 < decay <= 1 or min(clip_threshold, eps, scale_floor) <= 0:
            raise ValueError("Invalid moment decay, clipping threshold or stability floor")
        if lr < 0 or weight_decay < 0:
            raise ValueError("Learning rate and weight penalty must be nonnegative")
        super().__init__(params, dict(
            lr=lr, decay=decay, clip_threshold=clip_threshold, eps=eps,
            relative_scale=relative_scale, scale_floor=scale_floor, weight_decay=weight_decay,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Estimate the preconditioned direction without storing a dense moment matrix."""
        factored = gradient.ndim >= 2
        if not state:
            state["step"] = 0
            if factored:
                state["row"] = gradient.new_zeros(gradient.shape[:-1])
                state["column"] = gradient.new_zeros((*gradient.shape[:-2], gradient.size(-1)))
            else:
                state["second"] = torch.zeros_like(gradient)
        state["step"] += 1
        weight = state["step"] ** -group["decay"]
        squared = gradient.square().add_(group["eps"])
        if factored:
            rows = state["row"].lerp_(squared.mean(-1), weight)
            columns = state["column"].lerp_(squared.mean(-2), weight)
            row_scale = (rows / rows.mean(-1, keepdim=True)).rsqrt()
            direction = gradient * row_scale.unsqueeze(-1) * columns.rsqrt().unsqueeze(-2)
        else:
            second = state["second"].lerp_(squared, weight)
            direction = gradient * second.rsqrt()
        rms = direction.square().mean().sqrt()
        direction.div_((rms / group["clip_threshold"]).clamp_min(1))
        if group["relative_scale"]:
            scale = parameter.to(gradient.dtype).square().mean().sqrt().clamp_min(group["scale_floor"])
            direction.mul_(scale)
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.add_(direction, alpha=-group["lr"])
