"""Offline pairwise losses over policy scores or reference-adjusted log ratios."""
# DPO reference: https://arxiv.org/abs/2305.18290

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

Objective = Literal[
    "dpo", "ipo", "simpo", "orpo", "cpo", "hinge", "nca_pair", "apo_zero", "apo_down", "sppo_hard",
]
OBJECTIVES = ("dpo", "ipo", "simpo", "orpo", "cpo", "hinge", "nca_pair", "apo_zero", "apo_down", "sppo_hard")
REFERENCE_FREE = ("simpo", "orpo", "cpo")


def _log_odds(log_probability: Tensor) -> Tensor:
    """Evaluate log(p / (1-p)) without cancellation for p close to one."""
    log_probability = log_probability.clamp_max(-torch.finfo(log_probability.dtype).eps)
    return log_probability - torch.log(-torch.expm1(log_probability))


def pairwise_terms(
    method: Objective, chosen: Tensor, rejected: Tensor, beta: float, *,
    margin: float = 0., smoothing: float = 0., chosen_nll: Tensor | None = None,
) -> Tensor:
    """Return per-pair penalties. The caller selects sum or mean response scores."""
    winning, losing = beta * chosen, beta * rejected
    delta = winning - losing
    if method == "dpo":
        return (1 - smoothing) * F.softplus(-delta) + smoothing * F.softplus(delta)
    if method == "ipo":
        return (chosen - rejected - 0.5 / beta).square()
    if method == "simpo":
        return F.softplus(margin - delta)
    if method == "hinge":
        return (1 - delta).relu()
    if method == "apo_zero":
        return torch.sigmoid(-winning) + torch.sigmoid(losing)
    if method == "apo_down":
        return torch.sigmoid(winning) + torch.sigmoid(-delta)
    if method == "nca_pair":
        return F.softplus(-winning) + 0.5 * (F.softplus(winning) + F.softplus(losing))
    if method == "sppo_hard":
        return (chosen - 0.5 / beta).square() + (rejected + 0.5 / beta).square()
    if method == "orpo":
        return -chosen + beta * F.softplus(_log_odds(rejected) - _log_odds(chosen))
    if method == "cpo" and chosen_nll is not None:
        return chosen_nll + F.softplus(-delta)
    raise ValueError("Unknown preference objective or missing chosen-response NLL")
