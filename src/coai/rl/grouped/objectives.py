"""Group policy objectives with distinct clipping and reduction rules."""

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor

from .sequence import gspo_loss
from .vespo import VESPOConfig, vespo_weights

PolicyLoss = Literal["grpo", "gspo", "dapo", "dr_grpo", "sapo", "cispo", "rloo", "luspo", "vespo"]
POLICY_LOSSES = ("grpo", "gspo", "dapo", "dr_grpo", "sapo", "cispo", "rloo", "luspo", "vespo")


@dataclass(frozen=True)
class PolicyObjective:
    """A differentiable loss with a detached statistic for hard clipping."""

    loss: Tensor
    clip_fraction: Tensor


def reduce_policy(
    values: Tensor, mask: Tensor, method: PolicyLoss, horizon: int | None, *, per_sequence: bool = True,
) -> Tensor:
    """Apply the objective's denominator consistently to policy and regularizers."""
    values = values.masked_fill(~mask, 0)
    if method == "dr_grpo":
        if horizon is None or horizon < 1 or (mask.sum(-1) > horizon).any():
            raise ValueError("Dr. GRPO requires a fixed horizon covering every response")
        return values.sum() / (values.size(0) * horizon)
    if method == "luspo":
        return values.sum(-1).mean()
    if method in ("dapo", "cispo", "vespo") or (method == "grpo" and not per_sequence):
        return values.sum() / mask.sum()
    return (values.sum(-1) / mask.sum(-1)).mean()


def grouped_policy_loss(
    current: Tensor, behavior: Tensor, advantages: Tensor, mask: Tensor, *,
    method: PolicyLoss = "grpo", clip_low: float = 0.2, clip_high: float = 0.2,
    horizon: int | None = None, tau_positive: float = 1.0, tau_negative: float = 1.05,
    importance_cap: float = 2.0, per_sequence: bool = True,
    vespo: VESPOConfig = VESPOConfig(),
) -> PolicyObjective:
    """Evaluate a response group after sampling and reward estimation.

    The score tensors and mask are [responses, actions]. Advantages may
    be broadcast from one detached value per response. For RLOO, supply
    the leave-one-out baseline from relative_advantages. A trajectory uses
    the sum of action log probabilities in its score-function estimator.
    The caller must keep it on-policy. GSPO clips one ratio per sequence.
    DAPO implements token aggregation and asymmetric clipping within the
    current batch. Group sampling and reward shaping remain caller choices.
    """
    if method not in POLICY_LOSSES or current.ndim != 2 or not current.numel():
        raise ValueError("Unknown group loss or empty scores")
    if behavior.shape != current.shape or mask.shape != current.shape or mask.dtype != torch.bool:
        raise ValueError("Expected aligned behavior scores and boolean action mask")
    if not mask.any(-1).all() or not 0 <= clip_low < 1 or not 0 <= clip_high < math.inf:
        raise ValueError("Invalid response length or clipping bounds")
    if not all(0 < x < math.inf for x in (tau_positive, tau_negative, importance_cap)):
        raise ValueError("Temperatures and the importance cap must be finite and positive")
    if advantages.shape == current.shape[:1]:
        advantages = advantages[:, None].expand_as(current)
    if advantages.shape != current.shape:
        raise ValueError("Expected response or action advantages")
    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    score = current.to(dtype).masked_fill(~mask, 0)
    old = behavior.detach().to(dtype).masked_fill(~mask, 0)
    advantage = advantages.detach().to(dtype).masked_fill(~mask, 0)
    if not all(t.isfinite().all() for t in (score, old, advantage)):
        raise ValueError("Non-finite score or advantage in a valid position")
    zero = score.new_zeros(())
    if method in ("gspo", "luspo"):
        scalar = advantage.sum(-1) / mask.sum(-1)
        if method == "luspo":
            # The positive length multiplier commutes with the clipped
            # minimum. It cancels the mean in the log-ratio derivative.
            scalar = scalar * mask.sum(-1)
        result = gspo_loss(score, old, scalar, mask, clip_low=clip_low, clip_high=clip_high)
        return PolicyObjective(result.loss, result.clip_fraction)
    if method == "rloo":
        return PolicyObjective(-(score * advantage).sum(-1).mean(), zero)
    log_ratio = score - old
    if method == "vespo":
        scalar = advantage.sum(-1) / mask.sum(-1)
        weights = vespo_weights(log_ratio, mask, scalar, vespo)
        terms = -weights[:, None] * advantage * score
        fraction = zero
    elif method == "cispo":
        # The clipped importance weight is a coefficient, not the quantity
        # being differentiated. Above the cap the score still has a gradient.
        cap = math.log(importance_cap)
        weights = log_ratio.detach().clamp_max(cap).exp()
        terms = -weights * advantage * score
        fraction = (log_ratio.detach()[mask] > cap).float().mean()
    elif method == "sapo":
        # The derivative of the soft weight is one at ratio=1 for either
        # temperature. The cap avoids overflow in the saturated region.
        tau = torch.where(advantage > 0, tau_positive, tau_negative).to(dtype)
        ratio = log_ratio.clamp_max(60).exp()
        terms = -(4 / tau) * torch.sigmoid(tau * (ratio - 1)) * advantage
        fraction = zero
    else:
        # Select the active branch in log space so a large positive log
        # ratio with positive advantage never creates an infinite gradient.
        lower, upper = math.log1p(-clip_low), math.log1p(clip_high)
        chosen = torch.where(advantage >= 0, log_ratio.clamp_max(upper), log_ratio.clamp_min(lower))
        terms = -chosen.exp() * advantage
        outside = (log_ratio < lower) | (log_ratio > upper)
        fraction = outside[mask].float().mean()
    loss = reduce_policy(terms, mask, method, horizon, per_sequence=per_sequence)
    if not loss.isfinite():
        raise FloatingPointError("Non-finite group objective")
    return PolicyObjective(loss, fraction)


def overlength_penalty(lengths: Tensor, horizon: int, buffer: int) -> Tensor:
    """Linearly penalize the last buffer positions of a finite rollout horizon."""
    if not 0 < buffer <= horizon or (lengths < 0).any():
        raise ValueError("Invalid response lengths or penalty buffer")
    return ((horizon - buffer - lengths.float()) / buffer).clamp(-1, 0)
