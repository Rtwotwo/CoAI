"""Pointwise functions and the activation side of gated feed-forward layers."""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

Activation = Literal[
    "relu", "relu2", "gelu", "quick_gelu", "silu", "mish", "tanh", "sigmoid",
    "leaky_relu", "elu", "softplus", "swiglu", "geglu", "reglu", "bilinear", "glu",
]


class SquaredReLU(nn.Module):
    """Square the positive part without modifying the input in place."""

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs.relu().square()


class QuickGELU(nn.Module):
    """Approximate GELU with a scaled logistic gate."""

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs * torch.sigmoid(1.702 * inputs)


class SwiGLU(nn.Module):
    """Evaluate a packed [gate, value] projection with half-width output."""

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.size(-1) % 2:
            raise ValueError("Packed SwiGLU needs an even width")
        gate, value = inputs.chunk(2, -1)
        return functional.silu(gate) * value


POINTWISE = {
    "relu": nn.ReLU,
    "relu2": SquaredReLU,
    "gelu": nn.GELU,
    "quick_gelu": QuickGELU,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "softplus": nn.Softplus,
}

GATES = {
    "swiglu": nn.SiLU,
    "geglu": nn.GELU,
    "reglu": nn.ReLU,
    "bilinear": nn.Identity,
    "glu": nn.Sigmoid,
}


def activation_fn(name: str) -> nn.Module:
    """Construct a shape-preserving nonlinearity for one projection."""
    if name in POINTWISE:
        return POINTWISE[name]()
    if name in GATES:
        return GATES[name]()
    raise ValueError(f"Unknown activation: {name}")
