"""Dense update protocol, gradient validation and mixed-precision state restoration."""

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


def _coupled(parameter: Tensor, gradient: Tensor, group: dict) -> Tensor:
    """Add the derivative of the squared norm without mutating the observed gradient."""
    if not group["weight_decay"]:
        return gradient
    return gradient.add(parameter.to(gradient.dtype), alpha=group["weight_decay"])


class _DenseOptimizer(Optimizer):
    """Apply each rule once per observed parameter; skip missing gradients entirely."""

    def add_param_group(self, param_group: dict) -> None:
        """Validate per-group overrides before any parameter becomes trainable."""
        options = {**self.defaults, **param_group}
        _validate(options["lr"], options.get("betas", (0., 0.)), options["weight_decay"])
        if "eps" in options and (not math.isfinite(options["eps"]) or options["eps"] <= 0):
            raise ValueError("Expected a finite positive epsilon")
        for key in ("momentum", "alpha", "rho"):
            if key in options and not 0 <= options[key] < 1:
                raise ValueError(f"Invalid group option {key}")
        if "dampening" in options:
            if not 0 <= options["dampening"] <= 1:
                raise ValueError("Invalid group dampening")
            if options["nesterov"] and (not options["momentum"] or options["dampening"]):
                raise ValueError("Nesterov requires positive momentum and no dampening")
        for key in ("lr_decay", "momentum_decay", "initial_accumulator_value"):
            if key in options and (not math.isfinite(options[key]) or options[key] < 0):
                raise ValueError(f"Invalid group option {key}")
        super().add_param_group(param_group)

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
            self._step_group(group)
        return loss

    def _step_group(self, group: dict) -> None:
        """Apply the scalar rule unless an optimizer batches this group."""
        for parameter in group["params"]:
            if parameter.grad is not None:
                self.update(parameter, _gradient(parameter), self.state[parameter], group)
