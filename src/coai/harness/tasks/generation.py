"""Exact-match greedy generation against a bounded reference continuation."""

from ..backends.base import Backend
from .cases import Case


def evaluate(case: Case, backend: Backend) -> dict:
    """Keep generated IDs in the report and reject malformed backend outputs."""
    prediction = tuple(backend.generate(case.prompt, len(case.target), case.eos))
    if len(prediction) > len(case.target) or any(type(i) is not int or i < 0 for i in prediction):
        raise ValueError("The backend returned invalid generated IDs")
    if case.eos is not None and case.eos in prediction[:-1]:
        raise ValueError("The backend returned tokens after EOS")
    return {"prediction": list(prediction), "correct": prediction == case.target}
