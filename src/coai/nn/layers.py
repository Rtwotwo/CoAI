"""Token-wise transformations and rotary position encoding."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .activations import GATES, Activation, activation_fn


@dataclass(frozen=True)
class YaRN:
    """Interpolate slow rotary frequencies while preserving fast local rotations.

    The ramp is defined by rotation counts over the original training context.
    Unlike dynamic length-dependent scaling, this schedule is fixed for a
    request, so cached and newly computed keys use the same coordinates.
    """

    original_length: int
    factor: float
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    attention_factor: float | None = None

    def __post_init__(self) -> None:
        if self.original_length < 1 or self.factor < 1 or not self.beta_fast > self.beta_slow > 0:
            raise ValueError("Invalid YaRN length, extension factor or rotation boundaries")
        if self.attention_factor is not None and self.attention_factor <= 0:
            raise ValueError("Attention factor must be positive")

    def frequencies(self, indices: Tensor, base: float, dim: int) -> tuple[Tensor, float]:
        """Return blended inverse frequencies and a per-vector magnitude scale."""
        if base <= 1:
            raise ValueError("YaRN needs a base larger than one")

        def boundary(rotations: float) -> float:
            ratio = self.original_length / (2 * math.pi * rotations)
            return dim * math.log(ratio) / (2 * math.log(base))

        low = max(0, math.floor(boundary(self.beta_fast)))
        high = min(dim - 1, math.ceil(boundary(self.beta_slow)))
        ramp = ((indices.float() / 2 - low) / max(high - low, 1e-3)).clamp(0, 1)
        original = base ** (-indices.float() / dim)
        scale = self.attention_factor or (1 + 0.1 * math.log(self.factor))
        return original * (1 - ramp + ramp / self.factor), scale


class RotaryEmbedding(nn.Module):
    """Rotate adjacent channel pairs; leave trailing channels unchanged.

    Args:
        dim: Even number of channels to rotate per head.
        base: Frequency base of the geometric progression.
        scale: Linear position interpolation factor (one disables scaling).
    """

    def __init__(self, dim: int, base: float = 10000.0, scale: float = 1.0,
                 yarn: YaRN | None = None):
        super().__init__()
        if dim <= 0 or dim % 2 or base <= 0 or scale <= 0:
            raise ValueError("Expected positive even rotary width and positive base and scale")
        self.dim, self.base, self.scale = dim, base, scale
        if yarn is not None and scale != 1.0:
            raise ValueError("Use either YaRN or linear interpolation, not both")
        self.yarn = yarn
        # Integer indices survive model-wide casts to half precision.
        self.register_buffer("indices", torch.arange(0, dim, 2), persistent=False)

    def forward(self, inputs: Tensor, offset: int = 0) -> Tensor:
        """Encode [..., time, channels] starting at an absolute token offset."""
        if inputs.size(-1) < self.dim:
            raise ValueError("Rotary width exceeds the head width")
        positions = torch.arange(inputs.size(-2), device=inputs.device) + offset
        if self.yarn is None:
            frequencies, gain = self.base ** (-self.indices.float() / self.dim), 1.0
        else:
            frequencies, gain = self.yarn.frequencies(self.indices, self.base, self.dim)
        angles = (positions.float() / self.scale)[:, None] * frequencies
        cosine = (angles.cos() * gain).to(inputs.dtype)
        sine = (angles.sin() * gain).to(inputs.dtype)
        even, odd = inputs[..., :self.dim].unflatten(-1, (-1, 2)).unbind(-1)
        pairs = torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), -1)
        return torch.cat((pairs.flatten(-2), inputs[..., self.dim:]), dim=-1)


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
