"""MeanFlow and improved MeanFlow with a boundary velocity estimate.

References:
    Mean Flows for One-step Generative Modeling, https://arxiv.org/abs/2505.13447
    Improved Mean Flows, Algorithm 1, https://arxiv.org/abs/2512.02012

Time zero is clean, time one is noise. Networks predict the average velocity
over [r, t]. Forward-mode differentiation requires a JVP-capable network.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class MeanFlowResult:
    loss: Tensor
    average: Tensor
    target: Tensor
    derivative: Tensor


def _expand(t: Tensor, x: Tensor) -> Tensor:
    return t.reshape(-1, *([1] * (x.ndim - 1)))


def meanflow_loss(
    network, clean: Tensor, *, noise=None, r=None, t=None, improved=False,
    boundary_fraction=0.25, adaptive_power=0.0, generator=None, **condition,
) -> MeanFlowResult:
    """Regress the average velocity with a detached material derivative.

    For the original objective use the conditional tangent e - x. The
    improved boundary formulation uses u(z,t,t) as its own tangent. For
    both losses the JVP is taken at fixed lower endpoint r. Supplying r
    and t disables random sampling and boundary replacement.
    """
    if clean.ndim < 2 or not clean.numel() or not clean.is_floating_point():
        raise ValueError("Expected a nonempty floating point batch")
    if not 0 <= boundary_fraction <= 1 or not 0 <= adaptive_power <= 1:
        raise ValueError("Invalid sampling fraction or adaptive weighting exponent")
    if (r is None) != (t is None):
        raise ValueError("Pass both interval endpoints or neither")
    batch = clean.size(0)
    if noise is None:
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    if noise.shape != clean.shape or noise.device != clean.device or noise.dtype != clean.dtype:
        raise ValueError("Match the data shape, dtype and device")
    if r is None:
        times = torch.randn(2, batch, device=clean.device, dtype=clean.dtype, generator=generator)
        r, t = times.sigmoid().sort(0).values.unbind()
        boundary = torch.rand(batch, device=clean.device, generator=generator) < boundary_fraction
        r = torch.where(boundary, t, r)
    if any(u.shape != (batch,) or u.device != clean.device or not u.is_floating_point() for u in (r, t)):
        raise ValueError("Provide one floating point interval per sample")
    if not ((r >= 0) & (r <= t) & (t <= 1)).all():
        raise ValueError("Expected 0 <= r <= t <= 1")
    velocity = noise - clean
    z = clean + _expand(t.to(clean.dtype), clean) * velocity

    def field(x, low, high):
        output = network(x, low, high, **condition)
        if output.shape != x.shape:
            raise ValueError("Mean velocity and current state must have identical shapes")
        return output

    with torch.no_grad():
        tangent = field(z, t, t) if improved else velocity
    average, derivative = torch.func.jvp(
        field, (z, r, t), (tangent.detach(), torch.zeros_like(r), torch.ones_like(t)),
    )
    target = (velocity - _expand(t - r, clean) * derivative).detach()
    error = (average - target).flatten(1)
    if error.element_size() < 4:
        error = error.float()
    square = error.square().mean(1)
    weight = (square.detach() + 1e-3).pow(-adaptive_power)
    return MeanFlowResult((weight * square).mean(), average, target, derivative.detach())


@torch.no_grad()
def meanflow_sample(network, initial: Tensor, *, steps: int = 1, **condition) -> Tensor:
    """Take one direct jump or a sequence of decreasing average-flow steps."""
    if type(steps) is not int or steps <= 0 or initial.ndim < 2 or not initial.is_floating_point():
        raise ValueError("Expected a positive step count and a floating batch")
    grid = torch.linspace(1, 0, steps + 1, device=initial.device, dtype=initial.dtype)
    x = initial
    for t, r in zip(grid[:-1], grid[1:]):
        u = network(x, r.expand(x.size(0)), t.expand(x.size(0)), **condition)
        if u.shape != x.shape:
            raise ValueError("Velocity shape mismatch")
        x = x - (t - r) * u
    return x
