"""Model-independent, synchronous one-token interface for the Skydive harness.

Behavioral reference: https://openai.com/index/meet-skydive/
The contract and scheduling policy here are local to CoAI.
"""

from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeVar


@dataclass(frozen=True)
class Frame:
    """A read-only caller-owned payload. Equal keys must mean identical content."""

    key: str
    payload: object = field(repr=False, compare=False)
    at_ms: int = 0


@dataclass(frozen=True)
class Message:
    """ASR revisions share a segment ID and replace the previous partial."""

    kind: Literal["text", "asr"]
    text: str
    at_ms: int = 0
    segment_id: str | None = None
    final: bool = True


@dataclass(frozen=True)
class Snapshot:
    """Bounded inputs for one response. Times are monotonic milliseconds."""

    version: int
    response_id: int
    messages: tuple[Message, ...]
    frame: Frame | None = None

    @property
    def text(self) -> str:
        return "\n".join(message.text for message in self.messages)


@dataclass(frozen=True)
class ToolProposal:
    """Inert description only. The harness never interprets or executes arguments."""

    name: str
    arguments: str = "{}"


@dataclass(frozen=True)
class Step:
    """At most one token, optionally with decoded delta, EOS or a proposal."""

    token_id: int | None = None
    text: str = ""
    done: bool = False
    proposal: ToolProposal | None = None


State = TypeVar("State")


class StreamAdapter(Protocol[State]):
    """All calls are serialized. State, tokenization and model caches are private."""

    def start(self, snapshot: Snapshot) -> State:
        """Prefill the snapshot and return a fresh, mutable decoding state."""
        ...

    def step(self, state: State) -> Step:
        """Advance in place by at most one token. Return Step(done=True) at EOS."""
        ...

    def close(self, state: State) -> None:
        """Release a successfully started state once, even on interruption."""
        ...
