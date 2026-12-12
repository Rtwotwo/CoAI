"""Multiple-choice scoring with optional per-token length normalization."""

from ..backends.base import Backend
from .cases import Case
from .likelihood import checked_scores


def evaluate(case: Case, backend: Backend) -> dict:
    """Resolve equal scores by input order and preserve all candidate scores."""
    scores = checked_scores(backend, case.prompt, case.choices)
    if case.normalize:
        scores = [score / len(choice) for score, choice in zip(scores, case.choices)]
    index = max(range(len(scores)), key=scores.__getitem__)
    return {"scores": scores, "prediction": index, "correct": index == case.answer}
