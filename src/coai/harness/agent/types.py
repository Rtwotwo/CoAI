"""Immutable actions, visible events, stop reasons and policy signatures."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Action:
    """A named capability request. Arguments are a JSON object, not executable code."""

    tool: str
    arguments: dict


@dataclass(frozen=True)
class Event:
    """Immutable trace entry returned to the policy after every tool decision."""

    step: int
    tool: str
    arguments: str
    outcome: str
    observation: str


@dataclass(frozen=True)
class AgentResult:
    """Stop reason, optional final answer, call count and complete visible trace."""

    reason: str
    answer: str | None
    calls: int
    events: tuple[Event, ...]


Policy = Callable[[str, tuple[Event, ...]], Action | str]
Tool = Callable[..., str]
