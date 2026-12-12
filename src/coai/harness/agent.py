"""Bounded, auditable execution for caller-provided decision policies and tools."""

import json
from dataclasses import dataclass
from typing import Callable, Mapping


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


class AgentHarness:
    """Run a synchronous policy with explicit capability grants and independent budgets.

    A policy returns a final string or an Action. Unknown or unauthorized
    tools are never called. Attempts that reach a tool consume call budget,
    including exceptions. The harness never evaluates tool output as code.
    Registered Python callbacks are trusted and are not sandboxed or timed out.
    """

    def __init__(
        self, tools: Mapping[str, Tool] | None = None, *, max_steps: int = 8,
        max_calls: int = 4, max_chars: int = 4096,
        authorize: Callable[[Action], bool] | None = None,
    ):
        if min(max_steps, max_chars) <= 0 or max_calls < 0:
            raise ValueError("Invalid agent budgets")
        self.tools = dict(tools or {})
        if any(not isinstance(name, str) or not name or not callable(tool) for name, tool in self.tools.items()):
            raise ValueError("Each registered capability needs a nonempty name and callable")
        self.max_steps, self.max_calls = max_steps, max_calls
        self.max_chars, self.authorize = max_chars, authorize

    def run(self, prompt: str, policy: Policy) -> AgentResult:
        """Start with an empty trace. No state or permissions are inferred from the prompt."""
        events = []
        calls = 0
        for step in range(1, self.max_steps + 1):
            decision = policy(prompt, tuple(events))
            if isinstance(decision, str):
                return AgentResult("final", decision, calls, tuple(events))
            if not isinstance(decision, Action) or not isinstance(decision.tool, str):
                return AgentResult("invalid_action", None, calls, tuple(events))
            try:
                if not isinstance(decision.arguments, dict) or not all(
                    isinstance(key, str) for key in decision.arguments
                ):
                    raise ValueError("Tool arguments must be a JSON object")
                payload = json.dumps(decision.arguments, allow_nan=False, sort_keys=True)
            except (TypeError, ValueError, RecursionError):
                return AgentResult("invalid_action", None, calls, tuple(events))
            if len(payload) > self.max_chars or len(decision.tool) > self.max_chars:
                return AgentResult("input_limit", None, calls, tuple(events))
            name = decision.tool
            allowed = name in self.tools
            if allowed and self.authorize is not None:
                allowed = self.authorize(Action(name, json.loads(payload))) is True
            if not allowed:
                outcome, observation = "denied", "Capability not granted"
            elif calls >= self.max_calls:
                return AgentResult("call_limit", None, calls, tuple(events))
            else:
                calls += 1
                try:
                    observation = self.tools[name](**json.loads(payload))
                    if not isinstance(observation, str):
                        raise TypeError("Tools must return strings")
                    outcome = "truncated" if len(observation) > self.max_chars else "ok"
                except Exception as error:
                    outcome, observation = "error", type(error).__name__
            events.append(Event(step, name, payload, outcome, observation[:self.max_chars]))
        return AgentResult("step_limit", None, calls, tuple(events))
