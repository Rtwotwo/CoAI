"""Clipped policy optimization using one likelihood ratio per response."""
# GSPO reference: https://arxiv.org/abs/2507.18071

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class SequenceObjective:
    """Scalar loss with detached diagnostics for monitoring sequence updates."""

    loss: Tensor
    ratios: Tensor
    clip_fraction: Tensor


def sequence_log_ratio(current: Tensor, behavior: Tensor, mask: Tensor) -> Tensor:
    """Compute the log of a length-normalized response importance ratio.

    Inputs have shape [responses, actions]. Each True element represents a
    sampled action including the first EOS. The mean log difference makes
    the result invariant to duplicating all actions of one response. Padded
    entries are removed before subtraction, even when they contain NaNs.
    """
    if current.ndim != 2 or not current.numel() or behavior.shape != current.shape:
        raise ValueError("Expected aligned nonempty policy log probabilities")
    if mask.shape != current.shape or mask.dtype != torch.bool or not mask.any(-1).all():
        raise ValueError("Each response needs at least one valid action")
    if not current.is_floating_point() or not behavior.is_floating_point():
        raise TypeError("Log probabilities must be floating point tensors")
    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    numerator = current.to(dtype).masked_fill(~mask, 0)
    denominator = behavior.detach().to(dtype).masked_fill(~mask, 0)
    return (numerator - denominator).sum(-1) / mask.sum(-1)


def gspo_loss(
    current: Tensor,
    behavior: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip_low: float = 0.002,
    clip_high: float = 0.002,
) -> SequenceObjective:
    """Apply the GSPO surrogate to response-level advantages.

    Clipping is applied after aggregating token log probabilities. A positive
    advantage saturates above the upper bound. A negative advantage saturates
    below the lower bound. Old policy scores and advantages never receive
    gradients. Token entropy and reference KL are separate regularizers.
    """
    if not 0 <= clip_low < 1 or not 0 <= clip_high or not math.isfinite(clip_high):
        raise ValueError("Invalid asymmetric sequence clipping bounds")
    if advantages.shape != current.shape[:1]:
        raise ValueError("Provide one scalar advantage per response")
    log_ratio = sequence_log_ratio(current, behavior, mask)
    ratios = log_ratio.exp()
    if not ratios.isfinite().all():
        raise FloatingPointError("Non-finite response likelihood ratio")
    clipped = ratios.clamp(1 - clip_low, 1 + clip_high)
    weights = advantages.detach().to(ratios.dtype)
    loss = -torch.minimum(ratios * weights, clipped * weights).mean()
    return SequenceObjective(loss, ratios.detach(), (ratios != clipped).float().mean())
