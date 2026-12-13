"""Decoupled weight decay without contaminating the gradient moments."""
# AdamW reference: https://arxiv.org/abs/1711.05101

import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _validate
from .adam import adam_direction


def _adam_update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
    """Shrink the parameter directly before adding the bias-corrected direction."""
    if group.get("backend", "torch") == "cuda":
        _cuda_update(parameter, gradient, state, group)
        return
    parameter.mul_(1 - group["lr"] * group["weight_decay"])
    adam_direction(parameter, gradient, state, group)


def _cuda_update(parameter, gradient, state, group):
    """Fuse decoupled decay, both FP32 moments, AMSGrad and parameter update."""
    from ...kernels.cuda.runtime import launch

    if not parameter.is_contiguous() or parameter.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("CUDA AdamW expects contiguous FP32, FP16 or BF16 weights")
    if not parameter.is_cuda or gradient.dtype != torch.float32:
        raise ValueError("CUDA AdamW expects CUDA weights and FP32 accumulation")
    if not parameter.numel():
        return
    if "first" not in state:
        state["first"] = torch.zeros_like(parameter, dtype=torch.float32)
        state["second"] = torch.zeros_like(parameter, dtype=torch.float32)
    if group["amsgrad"] and "maximum" not in state:
        state["maximum"] = torch.zeros_like(state["first"])
    step = state.get("step", 0) + 1
    b1, b2 = group["betas"]
    maximum = state["maximum"] if group["amsgrad"] else None
    buffers = (state["first"], state["second"], maximum)
    for item in buffers:
        if item is not None and (item.shape != parameter.shape or item.dtype != torch.float32):
            raise ValueError("Invalid CUDA AdamW state")
    launch("adamw_step", parameter, (parameter.numel() + 255) // 256, 256,
           parameter, gradient.contiguous(), *buffers, parameter.numel(),
           float(1 - b1), float(1 - b2), float(1 - group["lr"] * group["weight_decay"]),
           float(group["lr"] / (1 - b1 ** step)), math.sqrt(1 - b2 ** step), float(group["eps"]))
    # The driver writes through raw pointers outside the PyTorch dispatcher.
    # Let autograd detect a stale saved parameter after an intervening step.
    for tensor in (parameter, *buffers):
        if tensor is not None:
            torch.autograd.graph.increment_version(tensor)
    state["step"] = step


class AdamW(_DenseOptimizer):
    """AdamW with an optional AMSGrad second-moment upper envelope."""

    update = staticmethod(_adam_update)

    def add_param_group(self, param_group):
        backend = param_group.get("backend", self.defaults["backend"])
        if backend not in ("torch", "cuda"):
            raise ValueError("Expected torch or cuda")
        super().add_param_group(param_group)

    def __init__(
        self, params: Parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01, amsgrad: bool = False,
        backend: str = "torch",
    ):
        _validate(lr, betas, weight_decay)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad,
            backend=backend,
        ))
