"""Validate capability requests and enforce independent call and text limits."""

import json
from typing import Callable, Mapping

from .types import Action, Event, Tool


def encode_action(action: Action) -> str:
    """Freeze JSON arguments before either the authorization or execution step."""
    if not isinstance(action.tool, str) or not action.tool:
        raise ValueError("A tool name must be a nonempty string")
    if not isinstance(action.arguments, dict) or not all(isinstance(key, str) for key in action.arguments):
        raise ValueError("Tool arguments must form a JSON object")
    return json.dumps(action.arguments, allow_nan=False, sort_keys=True)


def dispatch(
    step: int, request: Action, payload: str, tools: Mapping[str, Tool], *,
    authorize: Callable[[Action], bool] | None, remaining: int, max_chars: int,
) -> Event | None:
    """Return one auditable event or None when the next call exceeds its budget.

    The policy, authorizer and tool receive separate argument objects. A
    mutation by the authorizer cannot silently change the executed request.
    """
    name = request.tool
    allowed = name in tools
    if allowed and authorize is not None:
        allowed = authorize(Action(name, json.loads(payload))) is True
    if not allowed:
        outcome, observation = "denied", "Capability not granted"
    elif remaining <= 0:
        return None
    else:
        try:
            observation = tools[name](**json.loads(payload))
            if not isinstance(observation, str):
                raise TypeError("Tools must return strings")
            outcome = "truncated" if len(observation) > max_chars else "ok"
        except Exception as error:
            outcome, observation = "error", type(error).__name__
    return Event(step, name, payload, outcome, observation[:max_chars])
