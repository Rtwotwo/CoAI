"""Explicit Python plugin composition for the local agent runtime."""

from dataclasses import dataclass, field
from typing import Callable, Mapping

from .runtime import AgentHarness
from .types import Action, AgentResult, Event, Tool


@dataclass(frozen=True)
class AgentPlugin:
    """Offer registered tools, optional permission gates and immutable event observers.

    Callers construct plugins explicitly. There is no remote discovery or
    automatic package execution. Every configured gate must grant a call.
    An observer cannot inject another tool into an in-flight request.
    """

    name: str
    tools: Mapping[str, Tool] = field(default_factory=dict)
    before_tool: Callable[[Action], bool] | None = None
    after_tool: Callable[[Event], None] | None = None
    on_finish: Callable[[AgentResult], None] | None = None


def compose_agent(*plugins: AgentPlugin, max_steps: int = 8, max_calls: int = 4,
                  max_chars: int = 4096) -> AgentHarness:
    """Resolve names once, reject ambiguous registrations and preserve hook order."""
    import copy

    names: set[str] = set()
    tools: dict[str, Tool] = {}
    for plugin in plugins:
        if not plugin.name.strip() or plugin.name in names:
            raise ValueError("Each plugin requires a unique nonempty name")
        if tools.keys() & plugin.tools.keys():
            raise ValueError("Plugins cannot override another plugin's tool")
        if any(callback is not None and not callable(callback)
               for callback in (plugin.before_tool, plugin.after_tool, plugin.on_finish)):
            raise TypeError("Plugin hooks must be callable")
        names.add(plugin.name)
        tools.update(plugin.tools)

    def authorize(action: Action) -> bool:
        # Each gate must evaluate exactly the same proposed arguments.
        return all(
            plugin.before_tool(copy.deepcopy(action)) is True
            for plugin in plugins if plugin.before_tool is not None
        )

    def observed(event: Event) -> None:
        for plugin in plugins:
            if plugin.after_tool is not None:
                plugin.after_tool(event)

    def finished(result: AgentResult) -> None:
        for plugin in plugins:
            if plugin.on_finish is not None:
                plugin.on_finish(result)

    return AgentHarness(
        tools, max_steps=max_steps, max_calls=max_calls, max_chars=max_chars,
        authorize=authorize, on_event=observed, on_finish=finished,
    )
