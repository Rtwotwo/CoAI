"""Bounded-context log likelihood for continuations longer than the input window."""

import math
from collections.abc import Iterator

from ..backends.base import Backend
from .cases import Case, Tokens
from .likelihood import checked_scores


def windows(case: Case) -> Iterator[tuple[Tokens, Tokens]]:
    """Yield disjoint target chunks and the longest prefix fitting each chunk.

    Scoring N target tokens requires N-1 target input rows. Reserve at least
    one preceding row for the first prediction. The final short chunk can
    use more context than a full chunk. A stride of one maximizes context
    for every target, at the cost of recomputing neighboring prefixes.
    """
    if case.kind != "rolling":
        raise ValueError("Expected a rolling likelihood case")
    history = case.prompt + case.target
    first = len(case.prompt)
    for start in range(first, len(history), case.stride):
        stop = min(start + case.stride, len(history))
        left = max(0, stop - 1 - case.context_size)
        yield history[left:start], history[start:stop]


def evaluate(case: Case, backend: Backend) -> dict:
    """Score every continuation token once and expose the window count."""
    scores = [
        checked_scores(backend, prefix, (target,))[0]
        for prefix, target in windows(case)
    ]
    return {"log_probability": math.fsum(scores), "tokens": len(case.target), "windows": len(scores)}
