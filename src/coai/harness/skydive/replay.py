"""Virtual-time replay through the same input and commit paths as live ticks."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar

from .events import Cancel, Input, Metrics, Output, SkydiveConfig, check_ms
from .protocol import Frame, Message, Snapshot, Step, StreamAdapter
from .runtime import SkydiveHarness


State = TypeVar("State")


@dataclass(frozen=True)
class ReplayResult:
    """The bounded output tail, counters and ending time on the simulated clock."""

    outputs: tuple[Output, ...]
    metrics: Metrics
    elapsed_ms: int
    version: int


def replay_skydive(
    adapter: StreamAdapter[State], events: Iterable[Input], *,
    tick_ms: int = 10, prefill_ms: int = 0, config: SkydiveConfig = SkydiveConfig(),
) -> ReplayResult:
    """Replay ordered arrivals, injecting updates during prefill and each token.

    The first event is relative to time zero. Equal times preserve input order.
    Arrivals at the exact completion time take precedence over model output.
    Only one future input is buffered. A finite iterable and deterministic
    adapter give repeatable results. Durations are simulated service costs.
    """
    check_ms(tick_ms, "tick_ms")
    check_ms(prefill_ms, "prefill_ms")
    if not tick_ms:
        raise ValueError("tick_ms must be positive")

    def ordered():
        previous = 0
        for event in events:
            if not isinstance(event, (Message, Frame, Cancel)):
                raise TypeError("Expected Frame, Message or Cancel")
            check_ms(event.at_ms, "at_ms")
            if event.at_ms < previous:
                raise ValueError("Replay events must be ordered by at_ms")
            previous = event.at_ms
            yield event

    stream = ordered()
    upcoming = next(stream, None)
    now = 0

    def advance(target: int) -> None:
        nonlocal upcoming, now
        while upcoming is not None and upcoming.at_ms <= target:
            now = upcoming.at_ms
            harness.submit(upcoming)
            upcoming = next(stream, None)
        now = target

    class TimedAdapter:
        def start(self, snapshot: Snapshot) -> State:
            state = adapter.start(snapshot)
            try:
                advance(now + prefill_ms)
            except BaseException:
                adapter.close(state)
                raise
            return state

        def step(self, state: State) -> Step:
            result = adapter.step(state)
            advance(now + tick_ms)
            return result

        def close(self, state: State) -> None:
            adapter.close(state)

    with SkydiveHarness(TimedAdapter(), config, clock_ms=lambda: now) as harness:
        while True:
            wake = harness.next_tick_ms
            if upcoming is not None and (wake is None or upcoming.at_ms <= wake):
                advance(upcoming.at_ms)
            elif wake is not None:
                advance(wake)
                harness.tick()
            else:
                break
        return ReplayResult(harness.history, harness.metrics, now, harness.version)
