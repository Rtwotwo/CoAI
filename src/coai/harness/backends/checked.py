"""Paired local evaluation with cached and recomputed sequence scores."""

import math

from .decoder import DecoderBackend
from .teacher_forcing import TeacherForcingBackend


class CheckedBackend:
    """Require agreement on every candidate score and every generated token.

    Check before metric reduction so equal aggregate perplexity or accuracy
    cannot hide mismatches on individual continuations. A shorter output
    ending at an incorrect EOS is also a mismatch.
    """

    def __init__(self, model, *, atol=1e-5, rtol=1e-5):
        if not all(0 <= x < math.inf for x in (atol, rtol)):
            raise ValueError("Invalid local scoring tolerances")
        self.cached = DecoderBackend(model)
        self.reference = TeacherForcingBackend(model)
        self.atol, self.rtol = atol, rtol

    def scores(self, prompt, completions):
        actual = self.cached.scores(prompt, completions)
        expected = self.reference.scores(prompt, completions)
        if len(actual) != len(completions) or len(expected) != len(actual):
            raise ValueError("Unexpected number of continuation scores")
        for index, (observed, truth) in enumerate(zip(actual, expected)):
            if (not math.isfinite(observed) or not math.isfinite(truth)
                    or not math.isclose(observed, truth, rel_tol=self.rtol, abs_tol=self.atol)):
                raise ValueError(f"Candidate {index} has cached score {observed} and full score {truth}")
        return actual

    def generate(self, prompt, length, eos):
        actual = self.cached.generate(prompt, length, eos)
        expected = self.reference.generate(prompt, length, eos)
        if actual != expected:
            first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                         min(len(actual), len(expected)))
            raise ValueError(f"Cached and full decoding disagree at generated offset {first}")
        return actual
