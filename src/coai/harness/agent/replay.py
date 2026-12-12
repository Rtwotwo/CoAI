"""Replay a completed policy trace without invoking registered tools."""

from .dispatch import encode_action
from .types import Action, AgentResult, Event, Policy


def replay_trace(prompt: str, policy: Policy, trace: AgentResult) -> str:
    """Validate every decision and the final answer against a recorded trace.

    The policy sees only observations already recorded at each step. No
    capability registry is accepted, so replay never dispatches a tool.
    Policies themselves are ordinary caller-supplied Python callbacks.
    Incomplete traces have no final answer to verify and are rejected.
    """
    if trace.reason != "final" or trace.answer is None:
        raise ValueError("Replay requires a completed trace")
    history: tuple[Event, ...] = ()
    calls = 0
    for step, event in enumerate(trace.events, 1):
        if event.step != step or event.outcome not in ("ok", "truncated", "denied", "error"):
            raise ValueError(f"Malformed event at step {step}")
        decision = policy(prompt, history)
        if (not isinstance(decision, Action) or decision.tool != event.tool
                or encode_action(decision) != event.arguments):
            raise ValueError(f"Policy diverged at step {step}")
        calls += int(event.outcome != "denied")
        history += (event,)
    if calls != trace.calls:
        raise ValueError("Recorded call count is inconsistent")
    answer = policy(prompt, history)
    if not isinstance(answer, str) or answer != trace.answer:
        raise ValueError("Final answer differs from the recorded trace")
    return answer
