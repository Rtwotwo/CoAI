"""Summed continuation likelihoods with validation at the backend boundary."""

import math

from ..backends.base import Backend
from .cases import Case, Tokens


def checked_scores(backend: Backend, prompt: Tokens, alternatives: tuple[Tokens, ...]) -> list[float]:
    """Require one finite scalar in the original order for each completion."""
    scores = backend.scores(prompt, alternatives)
    if len(scores) != len(alternatives) or not all(math.isfinite(item) for item in scores):
        raise ValueError("Invalid backend likelihoods")
    return [float(score) for score in scores]


def evaluate(case: Case, backend: Backend) -> dict:
    """Exclude the prompt from both log probability and token count."""
    score, = checked_scores(backend, case.prompt, (case.target,))
    return {"log_probability": score, "tokens": len(case.target)}
