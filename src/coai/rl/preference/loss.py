"""Reference-based and reference-free preference training."""
# DPO reference: https://arxiv.org/abs/2305.18290

import math

import torch

from ...models import CausalLM
from .batch import PreferenceBatch, PreferenceResult
from .terms import OBJECTIVES, REFERENCE_FREE, Objective, pairwise_terms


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
    """Compute aligned preferences and detach the independent reference scores.

    ORPO and SimPO use mean log probabilities. CPO adds chosen-token NLL
    to a reference-free pair objective. The remaining anchored methods
    compare policy and frozen reference scores on identical token spans.
    """
    if method not in OBJECTIVES or not math.isfinite(beta) or beta <= 0:
        raise ValueError("Unknown preference rule or invalid temperature multiplier")
    if not 0 <= smoothing < 0.5 or (smoothing and method != "dpo"):
        raise ValueError("Label smoothing applies only to DPO")
    if not math.isfinite(margin) or margin < 0 or (margin and method != "simpo"):
        raise ValueError("A nonnegative target margin applies to SimPO only")
    if method in REFERENCE_FREE:
        if reference is not None:
            raise ValueError("This preference loss uses no reference")
    elif reference is None or reference is policy:
        raise ValueError("Provide an independent reference model")
    average = method in ("simpo", "ipo", "orpo")
    chosen, rejected = batch.scores(policy, average=average)
    if reference is not None:
        with torch.no_grad():
            baseline_chosen, baseline_rejected = batch.scores(reference, average=average)
        chosen, rejected = chosen - baseline_chosen, rejected - baseline_rejected
    nll = -chosen / batch.chosen_mask.sum(-1) if method == "cpo" else None
    terms = pairwise_terms(method, chosen, rejected, beta, margin=margin, smoothing=smoothing, chosen_nll=nll)
    return PreferenceResult(
        terms.mean(), beta * (chosen - rejected).detach(), beta * chosen.detach(), beta * rejected.detach(),
    )
