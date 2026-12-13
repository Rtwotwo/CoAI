"""Blockwise two-sided Shampoo preconditioning in ordinary PyTorch."""
# Shampoo reference: https://arxiv.org/abs/1802.09568

import torch

from ..base import _DenseOptimizer


def inverse_fourth_root(gram, epsilon):
    """Use a symmetric eigensolve and clamp roundoff below the PSD cone."""
    if gram.ndim < 2 or gram.size(-1) != gram.size(-2) or not 0 < epsilon < float("inf"):
        raise ValueError("Expected square matrices and positive regularization")
    symmetric = 0.5 * (gram + gram.transpose(-2, -1))
    eigenvalues, basis = torch.linalg.eigh(symmetric)
    powers = (eigenvalues.clamp_min(0) + epsilon).pow(-0.25)
    return (basis * powers.unsqueeze(-2)) @ basis.transpose(-2, -1)


class Shampoo(_DenseOptimizer):
    """Precondition independent gradient tiles by inverse Gram fourth roots.

    Matrix rows correspond to the first parameter axis. Remaining axes are
    flattened. Scalars and vectors use diagonal AdaGrad. A bounded tile
    avoids allocating a full embedding or vocabulary covariance matrix.
    Roots can be refreshed less often than the Gram updates. All persistent
    tensors use flat state keys for precise mixed-precision restoration.
    """

    def __init__(self, params, lr=1e-2, eps=1e-5, weight_decay=0., momentum=0.,
                 block_size=128, update_frequency=10):
        super().__init__(params, dict(lr=lr, eps=eps, weight_decay=weight_decay, momentum=momentum,
                                     block_size=block_size, update_frequency=update_frequency))

    def add_param_group(self, param_group):
        for name in ("block_size", "update_frequency"):
            value = param_group.get(name, self.defaults[name])
            if type(value) is not int or value < 1:
                raise ValueError(f"Expected a positive integer for {name}")
        super().add_param_group(param_group)

    @staticmethod
    def _tile(grad, state, name, group, refresh):
        rows, cols = grad.shape
        if name + "L" not in state:
            state[name + "L"] = grad.new_zeros(rows, rows)
            state[name + "R"] = grad.new_zeros(cols, cols)
        left = state[name + "L"].addmm_(grad, grad.T)
        right = state[name + "R"].addmm_(grad.T, grad)
        if refresh:
            state[name + "lroot"] = inverse_fourth_root(left, group["eps"])
            state[name + "rroot"] = inverse_fourth_root(right, group["eps"])
        return state[name + "lroot"] @ grad @ state[name + "rroot"]

    def update(self, parameter, gradient, state, group):
        state["step"] = state.get("step", 0) + 1
        if gradient.ndim < 2:
            if "squares" not in state:
                state["squares"] = torch.zeros_like(gradient)
            squared = state["squares"].addcmul_(gradient, gradient)
            direction = gradient * (squared + group["eps"]).rsqrt()
        else:
            matrix = gradient.flatten(1)
            result = torch.empty_like(matrix)
            size = group["block_size"]
            refresh = (state["step"] - 1) % group["update_frequency"] == 0
            for i in range(0, matrix.size(0), size):
                for j in range(0, matrix.size(1), size):
                    index = (slice(i, i + size), slice(j, j + size))
                    result[index] = self._tile(matrix[index], state, f"{i}_{j}_", group, refresh)
            direction = result.reshape_as(gradient)
        if group["momentum"]:
            if "velocity" not in state:
                state["velocity"] = torch.zeros_like(direction)
            direction = state["velocity"].mul_(group["momentum"]).add_(direction)
        weight = parameter.to(gradient.dtype).mul(1 - group["lr"] * group["weight_decay"])
        parameter.copy_(weight.add_(direction, alpha=-group["lr"]))
