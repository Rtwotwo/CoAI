"""Matrix momentum and Newton-Schulz orthogonalization."""
# Muon reference: https://github.com/KellerJordan/Muon

from collections.abc import Sequence
import math

import torch
from torch import Tensor

from ..adaptive.adamw import _adam_update
from ..base import Parameters, _DenseOptimizer, _validate
from .newton_schulz import _add_gram_update_, _restart_schedule, orthogonalize


class Muon(_DenseOptimizer):
    """Matrix momentum with orthogonalized updates and optional AdamW groups.

    Plain parameter iterables must contain matrices only. Use build_optimizer
    to place embeddings, output heads, scalars and vectors in AdamW groups.
    Set ns_backend="gram" for rectangular Gram Newton-Schulz iterations.
    ns_restarts counts completed iterations and defaults to (2,) at five
    steps with that backend. Both options may be overridden per group.
    """

    def __init__(
        self, params: Parameters, lr: float = 0.02, momentum: float = 0.95,
        steps: int = 5, weight_decay: float = 0.01, nesterov: bool = True,
        betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
        *, ns_backend: str = "standard", ns_restarts: Sequence[int] | None = None,
    ):
        _validate(lr, betas, weight_decay)
        _restart_schedule(steps, ns_backend, ns_restarts)
        if not 0 <= momentum < 1 or eps <= 0:
            raise ValueError("Invalid momentum, iteration count or epsilon")
        super().__init__(params, dict(
            lr=lr, momentum=momentum, steps=steps, weight_decay=weight_decay,
            nesterov=nesterov, matrix=True, betas=betas, eps=eps,
            ns_backend=ns_backend, ns_restarts=None if ns_restarts is None else tuple(ns_restarts),
        ))

    def add_param_group(self, param_group: dict) -> None:
        """Validate shape and restart overrides before touching momentum."""
        options = {**self.defaults, **param_group}
        _restart_schedule(options["steps"], options["ns_backend"], options["ns_restarts"])
        if options["matrix"]:
            params = param_group["params"]
            if isinstance(params, set):
                raise TypeError("Muon parameters require deterministic order")
            members = [params] if isinstance(params, Tensor) else list(params)
            if any(p.ndim != 2 or not p.numel() for p in members):
                raise ValueError("Expected nonempty matrices or a matrix=False group")
            param_group = {**param_group, "params": members}
        if options["ns_restarts"] is not None:
            param_group = {**param_group, "ns_restarts": tuple(options["ns_restarts"])}
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the original iteration for checkpoints predating Gram support."""
        for group in state_dict["param_groups"]:
            _restart_schedule(group["steps"], group.get("ns_backend", "standard"), group.get("ns_restarts"))
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            group.setdefault("ns_backend", "standard")
            group.setdefault("ns_restarts", None)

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
        scale = -group["lr"] * math.sqrt(max(1, parameter.size(0) / parameter.size(1)))
        decay = 1 - group["lr"] * group["weight_decay"]
        backend = group.get("ns_backend", "standard")
        restarts = group.get("ns_restarts")
        if backend == "gram" and parameter.dtype == direction.dtype:
            schedule = _restart_schedule(group["steps"], backend, restarts)
            _add_gram_update_(parameter, direction, group["steps"], schedule, decay=decay, scale=scale)
            return
        # Half-precision weights still require a full-precision product.
        update = orthogonalize(direction, group["steps"], backend=backend, restarts=restarts)
        parameter.mul_(decay)
        parameter.add_(update, alpha=scale)
