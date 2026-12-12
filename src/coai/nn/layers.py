"""Token-wise transformations and compatibility exports for rotary features."""

import torch
from torch import Tensor, nn

from .activations import GATES, Activation, activation_fn
from .position import RotaryEmbedding, YaRN

__all__ = ["Activation", "FeedForward", "RMSNorm", "RotaryEmbedding", "YaRN"]


class RMSNorm(nn.Module):
    """Normalize the last axis without centering or an additive bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, inputs: Tensor) -> Tensor:
        """Accumulate squared magnitudes in at least single precision."""
        states = inputs.float() if inputs.element_size() < 4 else inputs
        normalized = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight).to(inputs.dtype)


class FeedForward(nn.Module):
    """Bias-free pointwise MLP or gated FFN with explicit intermediate width."""

    def __init__(self, dim: int, hidden_dim: int, activation: Activation = "swiglu"):
        super().__init__()
        if min(dim, hidden_dim) < 1:
            raise ValueError("Invalid feed-forward width")
        self.activation = activation_fn(activation)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.gate = nn.Linear(dim, hidden_dim, bias=False) if activation in GATES else None
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        """Transform each token independently, preserving the input shape."""
        hidden = self.activation(self.up(inputs))
        if self.gate is not None:
            hidden = hidden * self.gate(inputs)
        return self.down(hidden)
