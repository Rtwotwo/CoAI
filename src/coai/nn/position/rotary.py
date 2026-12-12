"""Rotary features with fixed per-request frequency schedules."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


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

    def forward(self, inputs: Tensor, offset: int = 0, *, inverse: bool = False, stride: int = 1) -> Tensor:
        """Encode [..., time, channels] starting at an absolute token offset."""
        if inputs.size(-1) < self.dim:
            raise ValueError("Rotary width exceeds the head width")
        if stride < 1:
            raise ValueError("Rotary stride must be positive")
        positions = torch.arange(inputs.size(-2), device=inputs.device) * stride + offset
        if self.yarn is None:
            frequencies, gain = self.base ** (-self.indices.float() / self.dim), 1.0
        else:
            frequencies, gain = self.yarn.frequencies(self.indices, self.base, self.dim)
        angles = (positions.float() / self.scale)[:, None] * frequencies
        if inverse:
            angles, gain = -angles, 1.0 / gain
        cosine = (angles.cos() * gain).to(inputs.dtype)
        sine = (angles.sin() * gain).to(inputs.dtype)
        even, odd = inputs[..., :self.dim].unflatten(-1, (-1, 2)).unbind(-1)
        pairs = torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), -1)
        return torch.cat((pairs.flatten(-2), inputs[..., self.dim:]), dim=-1)
