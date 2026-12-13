"""Trust-region policy optimization with exact categorical KL curvature.

Reference: Schulman et al., https://arxiv.org/abs/1502.05477
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn.utils import parameters_to_vector


@dataclass(frozen=True)
class TrustRegionStep:
    accepted: bool
    gain: float
    divergence: float
    trials: int


def conjugate_gradient(product, rhs: Tensor, *, iterations=10, tolerance=1e-10):
    """Approximately solve a positive definite system without forming its matrix."""
    if rhs.ndim != 1 or not rhs.numel() or iterations < 1 or not tolerance > 0:
        raise ValueError("Expected a nonempty vector and positive solver settings")
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = residual.dot(residual)
    for _ in range(iterations):
        if squared <= tolerance:
            break
        projected = product(direction)
        curvature = direction.dot(projected)
        if curvature <= 0 or not torch.isfinite(curvature):
            raise FloatingPointError("Nonpositive or invalid curvature")
        scale = squared / curvature
        x = x + direction * scale
        residual = residual - projected * scale
        updated = residual.dot(residual)
        direction = residual + direction * (updated / squared)
        squared = updated
    return x


@torch.enable_grad()
def trpo_step(
    policy: nn.Module, observations: Tensor, actions: Tensor, advantages: Tensor, *,
    max_kl=0.01, damping=0.1, iterations=10, line_search=10, decay=0.5,
) -> TrustRegionStep:
    """Apply a full-batch categorical TRPO update to a deterministic logits module.

    Collect actions under the same policy in evaluation mode. The local
    reference is frozen before solving. Rejecting a line search or raising
    inside a trial restores the exact parameter values and module modes.
    """
    if not 0 < max_kl < math.inf or not 0 < damping < math.inf or not 0 < decay < 1 or line_search < 1:
        raise ValueError("Invalid trust-region settings")
    if actions.shape != advantages.shape or actions.dtype != torch.long or not actions.numel():
        raise ValueError("Expected an advantage per discrete action")
    params = [p for p in policy.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable policy parameters")
    modes = [(module, module.training) for module in policy.modules()]
    original = parameters_to_vector(params).detach().clone()

    @torch.no_grad()
    def install(vector):
        offset = 0
        for p in params:
            p.copy_(vector[offset:offset + p.numel()].view_as(p))
            offset += p.numel()

    accepted = False
    try:
        policy.eval()
        current = policy(observations).log_softmax(-1)
        if current.shape[:-1] != actions.shape or not current.isfinite().all() or not advantages.isfinite().all():
            raise ValueError("Use finite scores aligned with sampled actions")
        prior = current.detach().clone()

        def measures(logp):
            delta = logp - prior
            ratio = delta.gather(-1, actions.unsqueeze(-1)).squeeze(-1).exp()
            gain = ((ratio - 1) * advantages.detach()).mean()
            divergence = -(prior.exp() * delta).sum(-1).mean()
            return gain, divergence

        def derivative(scalar, *, graph=False):
            gradients = torch.autograd.grad(scalar, params, create_graph=graph, retain_graph=True)
            return torch.cat([g.reshape(-1) for g in gradients])

        gain, divergence = measures(current)
        gradient = derivative(gain)
        first = derivative(divergence, graph=True)

        def product(v):
            return derivative(first.dot(v)) + damping * v

        direction = conjugate_gradient(product, gradient, iterations=iterations)
        curvature = direction.dot(product(direction))
        if not torch.isfinite(curvature) or curvature <= 0:
            return TrustRegionStep(False, 0.0, 0.0, 0)
        delta = direction * (2 * max_kl / curvature).sqrt()
        with torch.no_grad():
            for i in range(line_search):
                install(original + delta * decay ** i)
                gain, divergence = measures(policy(observations).log_softmax(-1))
                if torch.isfinite(gain) and torch.isfinite(divergence) and gain > 0 and divergence <= max_kl:
                    accepted = True
                    return TrustRegionStep(True, gain.item(), divergence.item(), i + 1)
        return TrustRegionStep(False, 0.0, 0.0, line_search)
    finally:
        if not accepted:
            install(original)
        for module, mode in modes:
            module.training = mode
