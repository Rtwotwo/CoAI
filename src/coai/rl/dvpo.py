"""Two stages of Decoupled Value Policy Optimization (DVPO).

Huang et al., https://arxiv.org/abs/2502.16944, sections 3.2 and 3.3.
The caller supplies token values from a trajectory-conditioned Q network.
Only the offline stage uses rewards. No moving critic is trained with the policy.
"""

import torch
from torch import Tensor


def _check_batch(mask: Tensor, *tensors: Tensor) -> None:
    """Require one contiguous response per row, allowing either padding side."""
    if mask.dtype != torch.bool or mask.ndim != 2 or not mask.numel():
        raise ValueError("Expected a nonempty boolean [batch, time] mask")
    starts = mask & ~torch.nn.functional.pad(mask[:, :-1], (1, 0))
    if not (starts.sum(-1) == 1).all():
        raise ValueError("Each trajectory needs one contiguous span")
    for x in tensors:
        if x.shape != mask.shape or x.device != mask.device or not x.is_floating_point():
            raise ValueError("Supply one floating-point value per response position")
        if not x[mask].isfinite().all():
            raise ValueError("Nonfinite value in a response")


def dvpo_value_loss(values: Tensor, rewards: Tensor, mask: Tensor, *, gamma: float = 1.0) -> Tensor:
    """Fit the global value model by one-step semi-gradient TD on complete episodes.

    The last active action receives its observed reward with no bootstrap.
    To use a sequence score, place it on the last valid action and set the
    earlier rewards to zero. Targets never backpropagate through the successor.
    """
    _check_batch(mask, values, rewards)
    if not 0 <= gamma <= 1:
        raise ValueError("Discount must be in [0, 1]")
    with torch.no_grad():
        q = values.masked_fill(~mask, 0)
        future = torch.nn.functional.pad(q[:, 1:], (0, 1))
        target = rewards[mask] + gamma * future[mask]
    return (values[mask] - target).square().mean()


@torch.no_grad()
def dvpo_advantages(values: Tensor, mask: Tensor, *, eps: float = 1e-6) -> Tensor:
    """Normalize frozen Q scores over active tokens before policy minibatching."""
    _check_batch(mask, values)
    if not 0 < eps < float("inf"):
        raise ValueError("Normalization requires a positive finite epsilon")
    active = values[mask]
    if active.dtype in (torch.float16, torch.bfloat16):
        active = active.float()
    scores = (active - active.mean()) / (active.std(unbiased=False) + eps)
    return scores.new_zeros(mask.shape).masked_scatter_(mask, scores)


def dvpo_policy_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip: float = 0.2,
) -> Tensor:
    """Optimize the clipped surrogate while keeping old scores and advantages fixed."""
    _check_batch(mask, log_probs, old_log_probs, advantages)
    if not 0 < clip < 1:
        raise ValueError("Expected a clip radius in (0, 1)")
    ratio = (log_probs[mask] - old_log_probs.detach()[mask]).exp()
    credit = advantages.detach()[mask]
    return -torch.minimum(ratio * credit, ratio.clamp(1 - clip, 1 + clip) * credit).mean()
