"""Decoupled weight decay without contaminating the gradient moments."""
# AdamW reference: https://arxiv.org/abs/1711.05101

from ctypes import c_float
import math

import torch
from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _gradient, _validate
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
        if item is not None and (item.shape != parameter.shape or item.dtype != torch.float32
                                 or item.device != parameter.device or not item.is_contiguous()):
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


# Multi-tensor operations may be absent in older or reduced PyTorch builds.
_FOREACH_OPS = (
    "_foreach_mul_", "_foreach_lerp_", "_foreach_addcmul_", "_foreach_sqrt",
    "_foreach_div_", "_foreach_add_", "_foreach_addcdiv_",
)
_MAX_TENSORS = 128


def _validate_backend(backend: str, budget: int) -> None:
    if backend not in ("torch", "cuda", "foreach"):
        raise ValueError("Expected torch, cuda or foreach")
    if type(budget) is not int or budget <= 0:
        raise ValueError("foreach_max_bytes must be a positive integer")


def _foreach_update(params: list[Tensor], states: list[dict], step: int, group: dict) -> None:
    """Update a single device, parameter dtype and bias-correction step."""
    beta1, beta2 = group["betas"]
    # Promote only this batch. Never use a gradient as a scratch buffer.
    low = params[0].dtype in (torch.float16, torch.bfloat16)
    grads = [p.grad.float() for p in params] if low else [p.grad for p in params]
    for p, state in zip(params, states):
        if "step" not in state:
            state["first"] = torch.zeros_like(p, dtype=grads[0].dtype)
            state["second"] = torch.zeros_like(state["first"])
        if group["amsgrad"] and "maximum" not in state:
            state["maximum"] = torch.zeros_like(state["second"])
    first = [state["first"] for state in states]
    second = [state["second"] for state in states]

    decay = 1 - group["lr"] * group["weight_decay"]
    if low and params[0].device.type == "cpu":
        # CPU foreach can round the decay factor before multiplying the weight.
        for p in params:
            p.mul_(decay)
    else:
        torch._foreach_mul_(params, decay)
    torch._foreach_lerp_(first, grads, 1 - beta1)
    torch._foreach_mul_(second, beta2)
    torch._foreach_addcmul_(second, grads, grads, value=1 - beta2)
    del grads
    if group["amsgrad"]:
        maximum = [state["maximum"] for state in states]
        torch._foreach_maximum_(maximum, second)
        second = maximum
    denom = torch._foreach_sqrt(second)
    correction = math.sqrt(1 - beta2 ** step)
    if denom[0].is_cuda and denom[0].dtype == torch.float32:
        # CUDA scalar div_ rounds its divisor to FP32 before taking the
        # reciprocal. Foreach otherwise takes the reciprocal in double.
        torch._foreach_mul_(denom, 1.0 / c_float(correction).value)
    else:
        torch._foreach_div_(denom, correction)
    torch._foreach_add_(denom, group["eps"])
    torch._foreach_addcdiv_(params, first, denom, value=-group["lr"] / (1 - beta1 ** step))
    for state in states:
        state["step"] = step


class AdamW(_DenseOptimizer):
    """AdamW with optional AMSGrad and bounded multi-tensor updates.

    The default "torch" backend uses the scalar rule. Set backend="foreach"
    to batch compatible parameters, or "cuda" for the explicit fused kernel.
    foreach_max_bytes limits the batch's temporary tensor payload in bytes.
    Both options can be overridden per parameter group.
    """

    update = staticmethod(_adam_update)

    def add_param_group(self, param_group: dict) -> None:
        """Validate execution options, including groups added during fine-tuning."""
        _validate_backend(
            param_group.get("backend", self.defaults["backend"]),
            param_group.get("foreach_max_bytes", self.defaults["foreach_max_bytes"]),
        )
        super().add_param_group(param_group)

    def __init__(
        self, params: Parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01, amsgrad: bool = False,
        backend: str = "torch", *, foreach_max_bytes: int = 16 * 1024 * 1024,
    ):
        _validate(lr, betas, weight_decay)
        _validate_backend(backend, foreach_max_bytes)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a finite positive epsilon")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad,
            backend=backend, foreach_max_bytes=foreach_max_bytes,
        ))

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore CoAI moments and hyperparameters, retaining local execution options."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("Different number of parameter groups")
        groups = []
        for current, saved in zip(self.param_groups, saved_groups):
            if len(current["params"]) != len(saved["params"]):
                raise ValueError("Different number of parameters in AdamW group")
            for p, index in zip(current["params"], saved["params"]):
                state = state_dict["state"].get(index)
                if not state:
                    continue
                if type(state.get("step")) is not int or state["step"] < 0:
                    raise ValueError("Invalid AdamW step")
                for name in ("first", "second", "maximum"):
                    if name == "maximum" and name not in state:
                        continue
                    value = state.get(name)
                    if (not isinstance(value, Tensor) or value.layout != torch.strided
                            or not value.is_floating_point() or value.shape != p.shape):
                        raise ValueError(f"Invalid AdamW {name} buffer")
            groups.append(dict(saved, backend=current["backend"],
                               foreach_max_bytes=current["foreach_max_bytes"]))
        # _DenseOptimizer copies from the original buffers, avoiding a round
        # trip through the destination weight dtype on FP16/BF16 restores.
        super().load_state_dict({**state_dict, "param_groups": groups})
        # The fused CUDA kernel addresses moment buffers as flat arrays.
        for group in self.param_groups:
            if group["backend"] == "cuda":
                for p in group["params"]:
                    state = self.state.get(p, {})
                    for key in ("first", "second", "maximum"):
                        if key in state:
                            state[key] = state[key].contiguous()

    def _step_group(self, group: dict) -> None:
        """Bucket references only. Allocate temporary tensors one batch at a time."""
        if group["backend"] != "foreach":
            return super()._step_group(group)
        budget = group["foreach_max_bytes"]
        _validate_backend(group["backend"], budget)
        if (not all(callable(getattr(torch, op, None)) for op in _FOREACH_OPS)
                or (group["amsgrad"] and not callable(getattr(torch, "_foreach_maximum_", None)))):
            return super()._step_group(group)

        buckets = {}
        storages = set()
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if grad.layout != torch.strided or not p.is_floating_point():
                raise TypeError("Expected dense gradients on real floating-point parameters")
            if (p.device.type not in ("cpu", "cuda") or type(p) not in (Tensor, torch.nn.Parameter)
                    or type(grad) is not Tensor):
                return super()._step_group(group)
            # Shared weights must observe preceding writes in scalar order.
            storage = p.untyped_storage().data_ptr()
            if storage and storage in storages:
                return super()._step_group(group)
            storages.add(storage)
            if (p.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                    or not p.numel() or not p.is_contiguous() or not grad.is_contiguous()):
                buckets.setdefault(None, []).append(p)
                continue
            key = (p.device, p.dtype, self.state[p].get("step", 0))
            buckets.setdefault(key, []).append(p)

        for key, params in buckets.items():
            if key is None:
                for p in params:
                    self.update(p, _gradient(p), self.state[p], group)
                continue
            _, dtype, step = key
            # One denominator, plus an FP32 gradient copy for low-precision weights.
            per_element = 4 if dtype == torch.float32 else 8
            batch = []
            used = 0
            for p in params:
                size = p.numel() * per_element
                if batch and (used + size > budget or len(batch) == _MAX_TENSORS):
                    self._apply_batch(batch, step + 1, group)
                    batch = []
                    used = 0
                batch.append(p)
                used += size
            self._apply_batch(batch, step + 1, group)

    def _apply_batch(self, params: list[Tensor], step: int, group: dict) -> None:
        """A singleton, including any oversized tensor, uses legacy workspace."""
        if len(params) == 1:
            p = params[0]
            self.update(p, _gradient(p), self.state[p], group)
        else:
            _foreach_update(params, [self.state[p] for p in params], step, group)
