"""Stochastic gradient descent with dampened momentum and Nesterov look-ahead."""
# Stochastic approximation / SGD reference: https://doi.org/10.1214/aoms/1177729586

from torch import Tensor

from ..base import Parameters, _DenseOptimizer, _coupled, _validate


class SGD(_DenseOptimizer):
    """Perform a gradient step with optional velocity accumulation.

    The first observed gradient initializes velocity directly. Dampening
    applies only to subsequent observations. Missing gradients leave both
    the velocity and the parameter untouched, even with L2 regularization.
    """

    def __init__(
        self, params: Parameters, lr: float = 1e-3, momentum: float = 0.0,
        dampening: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False,
    ):
        _validate(lr, (0., 0.), weight_decay)
        if not 0 <= momentum < 1 or not 0 <= dampening <= 1:
            raise ValueError("Invalid momentum or dampening coefficient")
        if nesterov and (momentum == 0 or dampening != 0):
            raise ValueError("Nesterov requires positive momentum and no dampening")
        super().__init__(params, dict(
            lr=lr, momentum=momentum, dampening=dampening,
            weight_decay=weight_decay, nesterov=nesterov,
        ))

    @staticmethod
    def update(parameter: Tensor, gradient: Tensor, state: dict, group: dict) -> None:
        """Accumulate the velocity before applying an optional look-ahead term."""
        direction = _coupled(parameter, gradient, group)
        beta = group["momentum"]
        if beta:
            if "velocity" not in state:
                state["velocity"] = direction.clone()
            else:
                state["velocity"].mul_(beta).add_(direction, alpha=1 - group["dampening"])
            velocity = state["velocity"]
            direction = direction.add(velocity, alpha=beta) if group["nesterov"] else velocity
        parameter.add_(direction, alpha=-group["lr"])
