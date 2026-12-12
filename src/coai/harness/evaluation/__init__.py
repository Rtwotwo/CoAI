"""Model evaluation and backwards-compatible public entry points."""

from ..backends import Backend, DecoderBackend, TeacherForcingBackend, evaluation_mode
from ..reports import compare_reports, merge_shards
from ..tasks import Case, Tokens, read_cases
from .runner import EvaluationHarness

__all__ = [
    "Backend", "DecoderBackend", "TeacherForcingBackend", "evaluation_mode",
    "compare_reports", "merge_shards",
    "Case", "Tokens", "read_cases",
    "EvaluationHarness",
]
