"""Transparent optimizer implementations with explicit state precision and decoupled decay."""

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor
from torch.optim import Optimizer

Parameters = Iterable[Tensor] | Iterable[dict]


def _validate(lr: float, betas: tuple[float, float], weight_decay: float) -> None:
    if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Learning rate and weight decay must be finite and nonnegative")
    if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
        raise ValueError("Each beta must be in [0, 1)")


def _moment_dtype(parameter: Tensor) -> torch.dtype:
    """Preserve double precision for numerical checks and promote low precision states."""
    return torch.float64 if parameter.dtype == torch.float64 else torch.float32


def _gradient(parameter: Tensor) -> Tensor:
    if parameter.grad.layout != torch.strided or not parameter.is_floating_point():
        raise TypeError("Expected dense gradients on real floating-point parameters")
    return parameter.grad.to(_moment_dtype(parameter))


def _adam_update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
    """Perform an AdamW step with bias correction on the two moments separately."""
    if not state:
        state["step"] = 0
        state["first"] = torch.zeros_like(gradient)
        state["second"] = torch.zeros_like(gradient)
    state["step"] += 1
    step = state["step"]
    beta1, beta2 = group["betas"]
    first = state["first"].lerp_(gradient, 1 - beta1)
    second = state["second"].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
    denominator = second.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
    parameter.mul_(1 - group["lr"] * group["weight_decay"])
    parameter.addcdiv_(first, denominator, value=-group["lr"] / (1 - beta1 ** step))


class _DenseOptimizer(Optimizer):
    """Apply each rule once per observed parameter; skip missing gradients entirely."""

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore optimizer buffers without losing FP32 moments on FP16 weights."""
        super().load_state_dict(state_dict)
        for current, saved in zip(self.param_groups, state_dict["param_groups"]):
            for parameter, index in zip(current["params"], saved["params"]):
                for name, value in state_dict["state"].get(index, {}).items():
                    if isinstance(value, Tensor) and value.is_floating_point():
                        self.state[parameter][name] = value.to(
                            device=parameter.device, dtype=_moment_dtype(parameter), copy=True
                        )

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        """Optionally re-evaluate the objective, then update parameters without autograd."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self.update(parameter, _gradient(parameter), self.state[parameter], group)
        return loss


class AdamW(_DenseOptimizer):
    """Adam with a decoupled weight penalty, scalar time and two moments per tensor."""

    update = staticmethod(_adam_update)

    def __init__(
        self, params: Parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01,
    ):
        _validate(lr, betas, weight_decay)
        if eps <= 0:
            raise ValueError("eps must be positive")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))


class Lion(_DenseOptimizer):
    """Sign descent with separate interpolation rates for the update and momentum."""

    def __init__(
        self, params: Parameters, lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
    ):
        _validate(lr, betas, weight_decay)
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Form the sign from old momentum before updating that momentum in place."""
        if not state:
            state["momentum"] = torch.zeros_like(gradient)
        beta1, beta2 = group["betas"]
        momentum = state["momentum"]
        direction = momentum.lerp(gradient, 1 - beta1).sign_()
        parameter.mul_(1 - group["lr"] * group["weight_decay"])
        parameter.add_(direction, alpha=-group["lr"])
        momentum.lerp_(gradient, 1 - beta2)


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
