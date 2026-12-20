"""Execute caller-provided policies with independent resource budgets."""

from typing import Callable, Mapping

from .dispatch import dispatch, encode_action
from .types import Action, AgentResult, AgentStop, Event, Policy, Tool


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
        on_event: Callable[[Event], None] | None = None,
        on_finish: Callable[[AgentResult], None] | None = None,
    ):
        if min(max_steps, max_chars) <= 0 or max_calls < 0:
            raise ValueError("Invalid agent budgets")
        self.on_event, self.on_finish = on_event, on_finish
        self.tools = dict(tools or {})
        if any(not isinstance(name, str) or not name or not callable(tool) for name, tool in self.tools.items()):
            raise ValueError("Each registered capability needs a nonempty name and callable")
        self.max_steps, self.max_calls = max_steps, max_calls
        self.max_chars, self.authorize = max_chars, authorize

    def run(self, prompt: str, policy: Policy) -> AgentResult:
        """Start with an empty trace. No state or permissions are inferred from the prompt."""
        result = self._execute(prompt, policy)
        if self.on_finish is not None:
            self.on_finish(result)
        return result

    def _execute(self, prompt: str, policy: Policy) -> AgentResult:
        """Keep decision state local so separate runs do not share a transcript."""
        events = []
        calls = 0
        for step in range(1, self.max_steps + 1):
            decision = policy(prompt, tuple(events))
            if isinstance(decision, AgentStop):
                return AgentResult(decision.reason, None, calls, tuple(events))
            if isinstance(decision, str):
                return AgentResult("final", decision, calls, tuple(events))
            if not isinstance(decision, Action) or not isinstance(decision.tool, str):
                return AgentResult("invalid_action", None, calls, tuple(events))
            try:
                payload = encode_action(decision)
            except (TypeError, ValueError, RecursionError):
                return AgentResult("invalid_action", None, calls, tuple(events))
            if len(payload) > self.max_chars or len(decision.tool) > self.max_chars:
                return AgentResult("input_limit", None, calls, tuple(events))
            event = dispatch(
                step, decision, payload, self.tools, authorize=self.authorize,
                remaining=self.max_calls - calls, max_chars=self.max_chars,
            )
            if event is None:
                return AgentResult("call_limit", None, calls, tuple(events))
            calls += int(event.outcome != "denied")
            events.append(event)
            if self.on_event is not None:
                self.on_event(event)
        return AgentResult("step_limit", None, calls, tuple(events))
