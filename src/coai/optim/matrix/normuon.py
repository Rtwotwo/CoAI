"""Neuron-wise normalization of orthogonalized momentum (NorMuon, Algorithm 1)."""
# NorMuon reference: https://arxiv.org/abs/2510.05491

import math

import torch
from torch import Tensor

from ..adaptive.adamw import _adam_update
from ..base import Parameters
from .muon import Muon, orthogonalize


class NorMuon(Muon):
    """Maintain one additional second moment per output feature.

    The row dimension is defined by the original weight layout, even when
    Newton-Schulz transposes a tall matrix internally. The matrix update has
    RMS 0.2 before applying the learning rate. AdamW groups use their own
    learning rate and standard bias corrections.
    """

    def __init__(
        self, params: Parameters, lr: float = 0.02, momentum: float = 0.95,
        steps: int = 5, weight_decay: float = 0.01, betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8, beta2: float = 0.95,
    ):
        if not 0 <= beta2 < 1:
            raise ValueError("Expected a row decay in [0, 1)")
        super().__init__(params, lr, momentum, steps, weight_decay, False, betas, eps)
        self.defaults["beta2"] = beta2
        for group in self.param_groups:
            group.setdefault("beta2", beta2)

    def add_param_group(self, param_group):
        if "beta2" in param_group and not 0 <= param_group["beta2"] < 1:
            raise ValueError("Invalid row decay")
        if param_group.get("matrix", True):
            members = list(param_group["params"]) if not isinstance(param_group["params"], Tensor) else [param_group["params"]]
            if any(p.ndim != 2 or not p.numel() for p in members):
                raise ValueError("Expected nonempty matrices")
            param_group = {**param_group, "params": members}
        super().add_param_group(param_group)

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        if not group["matrix"]:
            _adam_update(parameter, gradient, state, group)
            return
        if not state:
            state["momentum"] = torch.zeros_like(gradient)
            state["row_square"] = gradient.new_zeros((gradient.size(0), 1))
        velocity = state["momentum"].lerp_(gradient, 1 - group["momentum"])
        polar = orthogonalize(velocity, group["steps"])
        average = state["row_square"].lerp_(polar.square().mean(dim=1, keepdim=True), 1 - group["beta2"])
        direction = polar / (average.sqrt() + group["eps"])
        # Keep the norm on-device. A zero gradient on the first step yields
        # a zero update while decoupled weight decay still applies.
        norm = direction.norm()
        direction = direction / torch.where(norm > 0, norm, torch.ones_like(norm))
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.add_(direction, alpha=-0.2 * group["lr"] * math.sqrt(parameter.numel()))
