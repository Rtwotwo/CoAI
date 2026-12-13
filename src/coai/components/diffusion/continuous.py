"""Noise-conditioned score matching and EDM in continuous noise coordinates.

A score network receives perturbed samples and one noise standard deviation
per example. An EDM residual network receives scaled samples and log noise.
The sampler accepts a *denoiser*, so preconditioning is applied exactly once.
"""
# Denoising score matching reference: https://arxiv.org/abs/1907.05600
# EDM reference: https://arxiv.org/abs/2206.00364

from collections.abc import Callable
import math

import torch
from torch import Tensor

Network = Callable[[Tensor, Tensor], Tensor]


def _broadcast(x: Tensor, sigma: Tensor) -> Tensor:
    if x.ndim < 2 or not x.numel() or not x.is_floating_point():
        raise ValueError("Expected a nonempty floating-point sample batch")
    if sigma.shape != (x.size(0),) or not sigma.is_floating_point() or sigma.device != x.device:
        raise ValueError("Expected one floating-point noise scale per example on the sample device")
    if not sigma.isfinite().all() or not (sigma > 0).all():
        raise ValueError("Noise standard deviations must be positive and finite")
    return sigma.reshape(-1, *([1] * (x.ndim - 1)))


def _predict(model: Network, x: Tensor, conditioning: Tensor) -> Tensor:
    result = model(x, conditioning)
    if result.shape != x.shape:
        raise ValueError("The prediction must have the same shape as the input")
    return result


def _perturb(clean: Tensor, sigma: Tensor, noise: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    scale = _broadcast(clean, sigma)
    if noise is None:
        noise = torch.randn_like(clean)
    if noise.shape != clean.shape:
        raise ValueError("Noise must match clean samples")
    return clean + scale * noise, noise, scale


def score_matching_loss(score: Network, clean: Tensor, sigma: Tensor, *, noise: Tensor | None = None) -> Tensor:
    """Denoising score matching weighted by variance, summed over features."""
    perturbed, epsilon, scale = _perturb(clean, sigma, noise)
    residual = scale * _predict(score, perturbed, sigma) + epsilon
    return 0.5 * residual.square().flatten(1).sum(1).mean()


@torch.no_grad()
def annealed_langevin(
    score: Network, initial: Tensor, sigmas: Tensor, *, steps: int = 10,
    step_size: float = 2e-5, generator: torch.Generator | None = None,
) -> Tensor:
    """Run a fixed number of Langevin transitions at each positive noise level."""
    _check_grid(sigmas, initial, terminal=False)
    if type(steps) is not int or steps < 1 or not 0 < step_size < math.inf:
        raise ValueError("Use a positive step count and finite step size")
    x = initial
    for sigma in sigmas:
        alpha = step_size * (sigma / sigmas[-1]).square()
        for _ in range(steps):
            drift = _predict(score, x, sigma.expand(x.shape[0]))
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
            x = x + 0.5 * alpha * drift + alpha.sqrt() * noise
    return x


def edm_denoise(model: Network, x: Tensor, sigma: Tensor, *, sigma_data: float = 0.5) -> Tensor:
    """Apply EDM skip, input, output and time coefficients to a residual network."""
    s = _broadcast(x, sigma)
    if not 0 < sigma_data < math.inf:
        raise ValueError("Invalid data standard deviation")
    variance = s.square() + sigma_data ** 2
    inv_std = variance.rsqrt()
    residual = _predict(model, x * inv_std, sigma.log() * 0.25)
    return (sigma_data ** 2 / variance) * x + (s * sigma_data * inv_std) * residual


def edm_loss(
    model: Network, clean: Tensor, sigma: Tensor, *, noise: Tensor | None = None, sigma_data: float = 0.5,
) -> Tensor:
    """Return mean variance-balanced reconstruction loss at caller-supplied scales."""
    noisy, _, s = _perturb(clean, sigma, noise)
    estimate = edm_denoise(model, noisy, sigma, sigma_data=sigma_data)
    weight = s.reciprocal().square() + sigma_data ** -2
    return ((estimate - clean).square() * weight).mean()


def karras_grid(
    steps: int, *, minimum: float = 0.002, maximum: float = 80.0,
    rho: float = 7.0, device=None, dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Construct the descending power-law grid followed by one exact zero."""
    if type(steps) is not int or steps < 2 or not 0 < minimum < maximum < math.inf or not 0 < rho < math.inf:
        raise ValueError("Invalid Karras schedule")
    if not dtype.is_floating_point:
        raise ValueError("Expected a floating-point grid")
    ramp = torch.linspace(0, 1, steps, device=device, dtype=torch.float64)
    high, low = maximum ** (1 / rho), minimum ** (1 / rho)
    sigmas = (high + ramp * (low - high)).pow(rho).to(dtype)
    if not (sigmas.diff() < 0).all() or not (sigmas[-1] > 0 and sigmas.isfinite().all()):
        raise ValueError("Grid collapsed in the requested precision")
    return torch.cat((sigmas, sigmas.new_zeros(1)))


def _check_grid(sigmas: Tensor, initial: Tensor, *, terminal: bool) -> None:
    if sigmas.ndim != 1 or sigmas.numel() < 1 + int(terminal) or not sigmas.is_floating_point():
        raise ValueError("Expected a vector of noise levels")
    if not sigmas.isfinite().all() or not (sigmas.diff() < 0).all():
        raise ValueError("Expected strictly decreasing finite scales")
    if not (sigmas[-1] == 0 if terminal else sigmas[-1] > 0):
        raise ValueError("Invalid terminal scale for this sampler")
    _broadcast(initial, sigmas[0].expand(initial.size(0)))


@torch.no_grad()
def edm_sample(denoise: Network, initial: Tensor, sigmas: Tensor, *, solver: str = "heun") -> Tensor:
    """Integrate the probability-flow ODE from a caller-scaled initial state.

    For unconditional generation initialize with sigma_max times standard
    Gaussian noise. Intermediate states can also be supplied for editing.
    The last step uses the denoised estimate directly to avoid dividing by 0.
    """
    _check_grid(sigmas, initial, terminal=True)
    if solver not in ("euler", "heun"):
        raise ValueError("Expected euler or heun")
    x = initial
    for index in range(sigmas.numel() - 1):
        current, following = sigmas[index], sigmas[index + 1]
        clean = _predict(denoise, x, current.expand(x.size(0)))
        if index == sigmas.numel() - 2:
            return clean
        slope = (x - clean) / current
        delta = following - current
        estimate = x + delta * slope
        if solver == "heun":
            refined = _predict(denoise, estimate, following.expand(x.size(0)))
            slope = (slope + (estimate - refined) / following) * 0.5
            estimate = x + delta * slope
        x = estimate
    raise RuntimeError("Missing integration interval")
