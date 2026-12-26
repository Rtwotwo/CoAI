"""Public event, policy and measurement types for one local stream."""

from dataclasses import dataclass
from typing import Literal

from .protocol import Frame, Message, ToolProposal


@dataclass(frozen=True)
class Cancel:
    """Stop watching and clear the current request. A new instruction re-arms it."""

    at_ms: int = 0


Input = Frame | Message | Cancel
OutputKind = Literal["token", "cancelled", "waiting", "rejected", "proposal", "done"]


@dataclass(frozen=True)
class Output:
    """Versioned delta or lifecycle notification. Only 'proposal' carries a proposal."""

    kind: OutputKind
    response_id: int
    version: int
    at_ms: int
    token_id: int | None = None
    text: str = ""
    reason: str = ""
    proposal: ToolProposal | None = None
    frame_key: str | None = None
    frame_at_ms: int | None = None


def check_ms(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class SkydiveConfig:
    """Bounds per session. Ages use capture time in the session clock domain."""

    proactive: bool = True
    max_messages: int = 32
    max_chars: int = 8192
    max_history: int = 512
    max_steps: int = 256
    max_frame_age_ms: int = 250
    proposal_timeout_ms: int = 500
    min_frame_interval_ms: int = 0

    def __post_init__(self):
        check_ms(self.min_frame_interval_ms, "min_frame_interval_ms")
        if type(self.proactive) is not bool:
            raise ValueError("proactive must be a bool")
        for key in ("max_messages", "max_chars", "max_history", "max_steps",
                    "max_frame_age_ms", "proposal_timeout_ms"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")


@dataclass
class Metrics:
    """Session counters and cumulative durations, except explicit last/max values."""

    frames: int = 0
    duplicate_frames: int = 0
    coalesced_frames: int = 0
    ignored_inputs: int = 0
    evicted_messages: int = 0
    evicted_outputs: int = 0
    starts: int = 0
    proactive_starts: int = 0
    steps: int = 0
    tokens: int = 0
    interruptions: int = 0
    cancellations: int = 0
    stale_prefills: int = 0
    stale_steps: int = 0
    completed: int = 0
    proposals: int = 0
    rejected: int = 0
    prefill_ms: int = 0
    decode_ms: int = 0
    guard_wait_ms: int = 0
    last_input_to_token_ms: int | None = None
    max_input_to_token_ms: int | None = None
    last_frame_age_ms: int | None = None
