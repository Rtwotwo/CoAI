"""Run an offline, synthetic progress monitor with a two-token adapter.

Behavioral reference: https://openai.com/index/meet-skydive/
No screen capture, speech recognition, external service, weights or actuator.
"""

from collections.abc import Iterator

from coai.harness.skydive import (
    Cancel, Frame, Message, SkydiveConfig, Snapshot, Step, ToolProposal, replay_skydive,
)


class ProgressReader:
    """The payload stands in for a local vision encoder's progress label."""

    def start(self, snapshot: Snapshot) -> Iterator[Step]:
        label = str(snapshot.frame.payload) if snapshot.frame else "unknown"
        proposal = None
        if label == "ready" and "Mark it" in snapshot.text:
            proposal = ToolProposal("highlight", '{"label":"ready"}')
        return iter((Step(text="Status "), Step(text=label, done=True, proposal=proposal)))

    def step(self, state: Iterator[Step]) -> Step:
        return next(state)

    def close(self, state: Iterator[Step]) -> None:
        pass


def main():
    trace = [
        Message("text", "Watch the progress label.", 0),
        Frame("a", "working", 0),
        Message("asr", "Mark", 14, "speech-1", final=False),
        Message("asr", "Mark it when ready.", 25, "speech-1"),
        Frame("b", "finishing", 58),
        Frame("c", "ready", 59),
        Frame("c", "ready", 95),  # A later capture confirms the proposal.
        Message("text", "Read again.", 100),
        Cancel(105),  # Cancels an in-flight step and disarms the watch.
        Frame("d", "working", 115),
    ]
    report = replay_skydive(ProgressReader(), trace, tick_ms=10,
                            config=SkydiveConfig(min_frame_interval_ms=40))
    for event in report.outputs:
        detail = event.proposal.name if event.proposal else event.text or event.reason
        print(f"{event.at_ms:3} ms  v{event.version}  response {event.response_id}  {event.kind:9} {detail}")
    m = report.metrics
    print(f"{m.starts} starts, {m.stale_steps} discarded steps, {m.coalesced_frames} coalesced frames")
    print(f"{m.proposals} inert proposals, {m.guard_wait_ms} ms waiting for confirmation")


if __name__ == "__main__":
    main()
