"""Trajectory-Aware Policy Optimization for grouped language model rollouts.

Cai et al., Eqs. (9), (13)-(15) and Sec. 4.1: https://arxiv.org/pdf/2610.13020v2
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..rollout import masked_mean
from .objectives import PolicyObjective


@dataclass(frozen=True)
class TAPOConfig:
    """Clipping widths at the first (max) and final (min) action.

    By default T is the valid length of each response. Set horizon to use a
    common T. The default reduction follows Eq. (14). Section 4.1 instead
    uses a token mean and adds outer importance bounds of [0.5, 10].
    """

    clip_low_max: float = 0.2
    clip_high_max: float = 0.2
    clip_low_min: float = 0.0003
    clip_high_min: float = 0.0004
    horizon: int | None = None
    per_sequence: bool = True
    dual_clip: bool = False

    def __post_init__(self) -> None:
        if not (0 <= self.clip_low_min <= self.clip_low_max < 1
                and 0 <= self.clip_high_min <= self.clip_high_max < math.inf):
            raise ValueError("Invalid TAPO clipping endpoints")
        if self.horizon is not None and (type(self.horizon) is not int or self.horizon < 1):
            raise ValueError("TAPO horizon must be a positive integer")
        if type(self.per_sequence) is not bool or type(self.dual_clip) is not bool:
            raise TypeError("Expected boolean reduction and dual clipping options")
        if self.dual_clip and (self.clip_low_max > 0.5 or self.clip_high_max > 9):
            raise ValueError("The dynamic interval must fit inside the dual clipping bounds")


def _log_bounds(steps: Tensor, config: TAPOConfig) -> tuple[Tensor, Tensor]:
    """Interpolate the ratio widths in inverse square root time (Eq. 13)."""
    lengths = steps[:, -1:]
    if config.horizon is not None:
        if (lengths > config.horizon).any():
            raise ValueError("TAPO horizon must cover every response")
        lengths = torch.full_like(lengths, config.horizon)
    end = lengths.rsqrt()
    # A one-action trajectory uses the first endpoint, avoiding 0 / 0.
    span = (1 - end).masked_fill(lengths == 1, 1)
    scale = (steps.clamp_min(1).rsqrt() - end) / span
    scale = scale.masked_fill(lengths == 1, 1)
    low = config.clip_low_min + (config.clip_low_max - config.clip_low_min) * scale
    high = config.clip_high_min + (config.clip_high_max - config.clip_high_min) * scale
    return torch.log1p(-low), torch.log1p(high)


def tapo_loss(
    current: Tensor, behavior: Tensor, advantages: Tensor, mask: Tensor, *,
    config: TAPOConfig = TAPOConfig(),
) -> PolicyObjective:
    """Minimize the negative TAPO surrogate for complete, ordered responses.

    Scores are sampled-action log probabilities of shape [responses, actions].
    Supply detached group-relative advantages as [responses] or aligned
    [responses, actions] values. Only current scores receive gradients.
    False mask entries are skipped in both prefix sums and action counts.
    The diagnostic counts valid prefixes outside the dynamic interval,
    irrespective of advantage sign.
    """
    if not isinstance(config, TAPOConfig):
        raise TypeError("Expected TAPOConfig")
    if current.ndim != 2 or not current.numel() or behavior.shape != current.shape:
        raise ValueError("Expected aligned nonempty matrices of log probabilities")
    if mask.shape != current.shape or mask.dtype != torch.bool:
        raise ValueError("Expected an aligned boolean action mask")
    if any(x.device != current.device for x in (behavior, mask, advantages)):
        raise ValueError("All TAPO inputs must share a device")
    if not all(x.is_floating_point() for x in (current, behavior, advantages)):
        raise TypeError("Log probabilities and advantages must be floating point")
    if not mask.any(-1).all():
        raise ValueError("Each response needs at least one valid action")
    if advantages.shape == current.shape[:1]:
        advantages = advantages[:, None].expand_as(current)
    if advantages.shape != current.shape:
        raise ValueError("Expected response or action advantages")

    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    score = current.to(dtype).masked_fill(~mask, 0)
    old = behavior.detach().to(dtype).masked_fill(~mask, 0)
    advantage = advantages.detach().to(dtype).masked_fill(~mask, 0)
    if not all(x.isfinite().all() for x in (score, old, advantage)):
        raise ValueError("Non-finite score or advantage at a valid action")

    # Eq. (9) includes the current action in the geometric prefix mean.
    steps = mask.cumsum(-1).to(dtype)
    prefix = (score.detach() - old).cumsum(-1) / steps.clamp_min(1)
    if not prefix.isfinite().all():
        raise FloatingPointError("Non-finite TAPO prefix log ratio")
    lower, upper = _log_bounds(steps, config)
    outside = ((prefix < lower) | (prefix > upper)) & mask

    # Eqs. (14)-(15): exp(score - sg(score)) is one with a local derivative.
    # Select the signed PPO branch before exp to avoid overflow on clipped rows.
    log_ratio = prefix + (score - score.detach())
    chosen = torch.where(advantage >= 0, log_ratio.clamp_max(upper), log_ratio.clamp_min(lower))
    if config.dual_clip:
        chosen = chosen.clamp(math.log(0.5), math.log(10.0))
    terms = -advantage * chosen.masked_fill(advantage == 0, 0).exp()
    loss = masked_mean(terms, mask, per_sequence=config.per_sequence)
    if not loss.isfinite():
        raise FloatingPointError("Non-finite TAPO loss")
    return PolicyObjective(loss, outside.sum() / mask.sum())
