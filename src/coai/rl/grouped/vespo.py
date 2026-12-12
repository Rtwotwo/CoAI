"""Sequence importance weighting for variational soft policy optimization."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class VESPOConfig:
    """Exponents and decay rates for positive and negative reward signals.

    A sequence weight peaks at ratio k / rate. The defaults favor increasing
    the likelihood of a positive response that has become less probable,
    and decreasing that of a negative one that has become more probable.
    """

    k_positive: float = 2.0
    rate_positive: float = 3.0
    k_negative: float = 3.0
    rate_negative: float = 2.0

    def __post_init__(self):
        values = self.k_positive, self.rate_positive, self.k_negative, self.rate_negative
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("VESPO exponents and rates must be positive and finite")


@torch.no_grad()
def vespo_weights(
    log_ratios: Tensor, mask: Tensor, advantages: Tensor, config: VESPOConfig = VESPOConfig(),
) -> Tensor:
    """Return a detached Gamma coefficient for each response.

    Use the log of the product of valid token ratios. Normalizing by the
    response length would change the kernel. Compute the attenuation via
    expm1 to preserve precision near the on-policy point. Bound extreme
    log ratios before exponentiation, including at the token level.

    See https://arxiv.org/abs/2602.10693 for the sequence reshaping rule.
    """
    if (log_ratios.ndim != 2 or not log_ratios.numel() or not log_ratios.is_floating_point()
            or mask.shape != log_ratios.shape or mask.dtype != torch.bool
            or advantages.shape != log_ratios.shape[:1] or not mask.any(dim=1).all()):
        raise ValueError("Expected token log ratios, a mask and one advantage per response")
    dtype = torch.float64 if log_ratios.dtype == torch.float64 else torch.float32
    valid = log_ratios.to(dtype).masked_fill(~mask, 0)
    if not valid.isfinite().all() or not advantages.isfinite().all():
        raise ValueError("Non-finite log ratios or response advantages")
    log_weight = valid.clamp(-20, 20).sum(1).clamp(math.log(1e-8), 20)
    positive = advantages >= 0

    def select(pos: float, neg: float) -> Tensor:
        return torch.where(positive, valid.new_tensor(pos), valid.new_tensor(neg))

    exponent = select(config.k_positive, config.k_negative)
    rate = select(config.rate_positive, config.rate_negative)
    coefficient = (exponent * log_weight - rate * log_weight.expm1()).exp()
    if not coefficient.isfinite().all():
        raise FloatingPointError("Non-finite VESPO coefficient")
    return coefficient
