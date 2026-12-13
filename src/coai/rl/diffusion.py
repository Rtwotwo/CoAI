"""Policy objectives for denoising chains and continuous action flows.

References:
    DPPO, Eq. 4.7: https://arxiv.org/abs/2409.00588
    DGPO (Luo et al.), Eq. 17: https://arxiv.org/abs/2510.08425
    DIPOLE, dichotomous score matching: https://arxiv.org/abs/2601.00898
    RLDT, Eqs. 6 and 13: https://arxiv.org/abs/2606.08602

These functions take precomputed network evaluations. Callers retain control
of the simulator, trajectory generation, critic fitting and sampler schedule.
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def dppo_loss(logp: Tensor, behavior: Tensor, advantage: Tensor, *, discount=0.99, clip=0.2,
              valid: Tensor | None = None) -> Tensor:
    """Clip action log-density ratios at each step of a reverse diffusion chain.

    The final axis is ordered from noisy to clean. All preceding axes index
    environment decisions. The input advantage is estimated once per decision.
    """
    if logp.shape != behavior.shape or advantage.shape != logp.shape[:-1] or logp.ndim < 2 or not logp.numel():
        raise ValueError("Expected [decisions, denoising steps] scores")
    if not 0 <= discount <= 1 or not 0 <= clip < 1:
        raise ValueError("Invalid denoising discount or clip bound")
    if valid is None:
        valid = torch.ones_like(advantage, dtype=torch.bool)
    if valid.shape != advantage.shape or valid.dtype != torch.bool or not valid.any():
        raise ValueError("Select at least one valid environment decision")
    steps = torch.arange(logp.size(-1) - 1, -1, -1, device=logp.device)
    weight = advantage.detach()[valid].unsqueeze(-1)
    weight = weight * discount ** steps
    delta = logp[valid] - behavior.detach()[valid]
    chosen = torch.where(weight >= 0, delta.clamp_max(math.log1p(clip)), delta.clamp_min(math.log1p(-clip)))
    return -(weight * chosen.exp()).mean()


def diffusion_dgpo_loss(prediction, reference, clean, rewards, *, beta=1.0, timestep_weight=None):
    """Optimize a group preference using signed relative denoising errors.

    Use the same noise and timestep across candidates for each condition.
    The factor T in Eq. 17 is absorbed into beta. This routine expects
    predictions in clean-data coordinates, including for a flow backbone.
    """
    if prediction.shape != clean.shape or reference.shape != clean.shape or clean.ndim < 3:
        raise ValueError("Expected [batch, group, ...] predictions and targets")
    if rewards.shape != clean.shape[:2] or clean.size(1) < 2 or not 0 < beta < math.inf:
        raise ValueError("Invalid reward group or scale")
    reward = rewards.detach().float()
    centered = reward - reward.mean(1, keepdim=True)
    advantage = centered / centered.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    error = (prediction - clean.detach()).flatten(2).square().sum(-1)
    base = (reference.detach() - clean.detach()).flatten(2).square().sum(-1)
    difference = (advantage * (error - base)).sum(1)
    if timestep_weight is not None:
        if timestep_weight.shape != difference.shape or not (timestep_weight >= 0).all():
            raise ValueError("Expected nonnegative weights per condition")
        difference = difference * timestep_weight.detach()
    return F.softplus(beta * difference).mean()


def dipole_loss(positive, negative, noise, credit, *, beta=1.0):
    """Fit two complementary noise predictors on one offline action batch."""
    if positive.shape != noise.shape or negative.shape != noise.shape or noise.ndim < 2:
        raise ValueError("Expected matching noise and branch predictions")
    if credit.shape != noise.shape[:1] or not 0 < beta < math.inf:
        raise ValueError("Expected one credit per action and a positive scale")
    gate = torch.sigmoid(beta * credit.detach())
    pos = (positive - noise.detach()).flatten(1).square().sum(-1)
    neg = (negative - noise.detach()).flatten(1).square().sum(-1)
    return (gate * pos + (1 - gate) * neg).mean()


def dipole_guidance(positive, negative, *, strength=1.0):
    """Combine dichotomous predictions at the same noisy state and time."""
    if positive.shape != negative.shape or not 0 <= strength < math.inf:
        raise ValueError("Invalid guidance coefficient or shape")
    return positive + strength * (positive - negative)


def density_transport_loss(velocity, endpoints, score, time, *, bandwidth=1.0, temperature=1.0):
    """Return the negative RLDT ascent surrogate for a Gaussian Stein kernel.

    Each row contains K endpoint particles [B,K,D] for the same conditioning
    state, and score contains corresponding gradients of the target log
    density. Particles and score estimates remain detached. The repulsion
    term uses derivatives with respect to the source particle.
    """
    if velocity.ndim != 3 or not velocity.numel() or velocity.shape != endpoints.shape or score.shape != velocity.shape:
        raise ValueError("Expected aligned particle batches")
    if time.shape != velocity.shape[:2] or not ((time >= 0) & (time < 1)).all():
        raise ValueError("Every particle needs a time in [0,1)")
    if not all(0 < v < math.inf for v in (temperature, bandwidth)):
        raise ValueError("Expected positive temperature and bandwidth")
    with torch.no_grad():
        displacement = endpoints[:, :, None] - endpoints[:, None, :]
        kernel = (-displacement.square().sum(-1) / (2 * bandwidth ** 2)).exp()
        gradient = score[:, None, :] + displacement / bandwidth ** 2
        transport = (kernel[..., None] * gradient).mean(2)
        transport = transport / (temperature * (1 - time[..., None]))
    return -(velocity * transport).sum(-1).mean()
