"""Offline pairwise preference objectives on teacher-forced token sequences."""

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as functional

from ..models import CausalLM
from .objectives import token_log_probs

Objective = Literal["dpo", "ipo", "simpo"]


@dataclass(frozen=True)
class PreferenceBatch:
    """Paired completions of equal padded width with one shared prompt per pair.

    masks are aligned to token IDs, not to predictor positions. Each mask
    selects one contiguous response after at least one prompt token. Padding
    IDs must be valid vocabulary entries; false mask positions are not scored.
    """

    chosen: Tensor
    rejected: Tensor
    chosen_mask: Tensor
    rejected_mask: Tensor

    def __post_init__(self) -> None:
        if self.chosen.ndim != 2 or self.chosen.shape != self.rejected.shape or not self.chosen.numel():
            raise ValueError("Expected paired nonempty [batch, time] sequence matrices")
        if self.chosen.dtype != torch.long or self.rejected.dtype != torch.long:
            raise TypeError("Expected long token IDs")
        if self.chosen.device != self.rejected.device:
            raise ValueError("Both completion batches must share a device")
        starts = []
        for mask in (self.chosen_mask, self.rejected_mask):
            if mask.dtype != torch.bool or mask.shape != self.chosen.shape or mask.device != self.chosen.device:
                raise ValueError("Each boolean response mask must align to its tokens")
            boundaries = mask[:, 1:] & ~mask[:, :-1]
            if mask[:, 0].any() or (boundaries.sum(1) != 1).any():
                raise ValueError("Every pair needs a prompt and exactly one nonempty response span")
            starts.append(boundaries.long().argmax(1) + 1)
        columns = torch.arange(self.chosen.size(1), device=self.chosen.device)
        prompt = columns < starts[0][:, None]
        if not torch.equal(*starts) or ((self.chosen != self.rejected) & prompt).any():
            raise ValueError("Chosen and rejected completions must share their prompt")

    def scores(self, model: CausalLM, *, average: bool) -> tuple[Tensor, Tensor]:
        """Score both completions in one model call and mask only the predicted tokens."""
        tokens = torch.cat((self.chosen, self.rejected))
        mask = torch.cat((self.chosen_mask, self.rejected_mask))[:, 1:]
        selected = token_log_probs(model(tokens), tokens)
        scores = selected.masked_fill(~mask, 0).sum(-1)
        if average:
            scores = scores / mask.sum(-1)
        return scores.chunk(2)


@dataclass(frozen=True)
class PreferenceResult:
    """Differentiable mean loss with detached per-example diagnostics."""

    loss: Tensor
    margin: Tensor
    chosen_score: Tensor
    rejected_score: Tensor

    @property
    def accuracy(self) -> Tensor:
        """Fraction whose implicit reward margin is positive."""
        return self.margin.gt(0).float().mean()


def preference_loss(
    policy: CausalLM,
    batch: PreferenceBatch,
    *,
    method: Objective = "dpo",
    reference: CausalLM | None = None,
    beta: float = 0.1,
    margin: float = 0.0,
    smoothing: float = 0.0,
) -> PreferenceResult:
    """Compare two responses with DPO, IPO or a reference-free SimPO margin.

    DPO uses summed log probabilities. IPO and SimPO length-normalize each
    sequence independently. Only DPO accepts label noise; only SimPO accepts
    an explicit target margin in scaled reward units. A reference policy
    receives no gradients. Its tokenizer and vocabulary must match the actor.
    """
    if method not in ("dpo", "ipo", "simpo") or not math.isfinite(beta) or beta <= 0:
        raise ValueError("Unknown preference rule or invalid temperature multiplier")
    if not 0 <= smoothing < 0.5 or (smoothing and method != "dpo"):
        raise ValueError("Label smoothing in [0, 0.5) applies to DPO only")
    if not math.isfinite(margin) or margin < 0 or (margin and method != "simpo"):
        raise ValueError("A nonnegative target margin applies to SimPO only")
    if method == "simpo":
        if reference is not None:
            raise ValueError("SimPO uses no reference model")
    elif reference is None or reference is policy:
        raise ValueError("DPO and IPO require an independent reference model")
    average = method != "dpo"
    chosen, rejected = batch.scores(policy, average=average)
    if reference is not None:
        with torch.no_grad():
            baseline_chosen, baseline_rejected = batch.scores(reference, average=average)
        chosen = chosen - baseline_chosen
        rejected = rejected - baseline_rejected
    difference = chosen - rejected
    scaled = beta * difference
    if method == "ipo":
        losses = (difference - 0.5 / beta).square()
    elif method == "simpo":
        losses = functional.softplus(margin - scaled)
    else:
        losses = (1 - smoothing) * functional.softplus(-scaled) + smoothing * functional.softplus(scaled)
    return PreferenceResult(
        losses.mean(), scaled.detach(), beta * chosen.detach(), beta * rejected.detach()
    )
