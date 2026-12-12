"""Local model evaluation and controlled tool-use loops."""

from .agent import Action, AgentHarness, AgentResult, Event, replay_trace
from .backends import Backend, DecoderBackend, TeacherForcingBackend
from .evaluation import EvaluationHarness
from .reports import compare_reports, merge_shards
from .tasks import Case, read_cases

from .agent import AgentPlugin, compose_agent
from .backends import SGLangBackend

__all__ = [
    "AgentPlugin", "compose_agent", "SGLangBackend",
    "Action", "AgentHarness", "AgentResult", "Event", "replay_trace",
    "Backend", "DecoderBackend", "TeacherForcingBackend",
    "EvaluationHarness",
    "compare_reports", "merge_shards",
    "Case", "read_cases",
]
