"""Deterministic service-cost comparisons on synthetic observations."""

import pytest

from coai.harness.skydive import (
    Cancel, Frame, Message, SkydiveConfig, Snapshot, Step, ToolProposal, replay_skydive,
)


class Readout:
    def __init__(self):
        self.starts = 0
        self.closed = 0

    def start(self, snapshot):
        self.starts += 1
        return snapshot

    def step(self, state):
        return Step(state.frame.payload if state.frame else None, state.text, True)

    def close(self, state):
        self.closed += 1


def test_latest_frame_vs_naive_fifo_same_workload_and_last_result():
    # One frame at the start, then eight during each of five decode calls.
    # Each request costs two virtual ms of prefill and eight of decoding.
    prompt = Message("text", "read")
    times = [0] + [base + i for base in range(0, 50, 10) for i in range(3, 11)]
    frames = [Frame(str(t), t, t) for t in times]
    naive = Readout()
    elapsed = 0
    for i, frame in enumerate(frames, start=1):
        state = naive.start(Snapshot(i, i, (prompt,), frame))
        latest = naive.step(state)
        naive.close(state)
        elapsed = max(elapsed, frame.at_ms) + 2 + 8

    model = Readout()
    result = replay_skydive(model, iter([prompt, *frames]), prefill_ms=2, tick_ms=8)
    assert result == replay_skydive(Readout(), [prompt, *frames], prefill_ms=2, tick_ms=8)
    visible = [out for out in result.outputs if out.kind == "token"]
    assert [(out.token_id, out.text) for out in visible] == [(latest.token_id, latest.text)] == [(50, "read")]
    assert result.metrics.frames == naive.starts == naive.closed == 41
    assert model.starts == model.closed == result.metrics.starts == result.metrics.steps == 6
    assert result.metrics.stale_steps == result.metrics.interruptions == 5
    assert result.metrics.coalesced_frames == naive.starts - model.starts == 35
    assert result.metrics.prefill_ms == 12 and result.metrics.decode_ms == 48
    assert result.elapsed_ms == 60 < elapsed == 410
    assert result.metrics.last_input_to_token_ms == result.metrics.last_frame_age_ms == 10
    assert visible[0].at_ms - times[-1] == 10 < elapsed - times[-1] == 360

    # The same trace with a visual start budget. No extra waiting for the
    # final token in this burst, and no prefill for intermediate snapshots.
    limited = replay_skydive(Readout(), [prompt, *frames], tick_ms=8, prefill_ms=2,
                             config=SkydiveConfig(min_frame_interval_ms=50))
    assert limited.metrics.starts == limited.metrics.steps == 2
    assert limited.metrics.coalesced_frames == 39
    assert limited.metrics.stale_steps == 1
    assert limited.metrics.prefill_ms + limited.metrics.decode_ms == 20
    assert limited.elapsed_ms == 60 and limited.outputs[-2].token_id == latest.token_id


@pytest.mark.parametrize("edit", [Message("text", "edit", 12), Message("asr", "edit", 12, "s")])
def test_new_instruction_bypasses_visual_throttle(edit):
    events = [Message("text", "watch"), Frame("a", 0), Frame("b", 1, 5), edit, Frame("c", 2, 12)]
    report = replay_skydive(Readout(), events, config=SkydiveConfig(min_frame_interval_ms=100))
    assert report.metrics.starts == 2 and report.elapsed_ms == 22
    assert report.outputs[-2].text == "watch\nedit" and report.outputs[-2].token_id == 2


def test_arrivals_during_prefill_skip_decode_and_on_step_boundary_win():
    events = [
        Message("text", "a", 0), Message("asr", "b", 2, "s", False),
        Message("asr", "c", 14, "s"), Frame("x", 7, 45), Frame("x", 7, 100),
    ]
    result = replay_skydive(Readout(), events, prefill_ms=2)
    assert result.metrics.stale_prefills == 1
    assert result.metrics.stale_steps == 1
    assert result.metrics.starts == 4 and result.metrics.steps == 3
    assert result.metrics.proactive_starts == 1 and result.metrics.duplicate_frames == 1
    assert result.metrics.last_input_to_token_ms == result.metrics.max_input_to_token_ms == 12
    assert [(o.at_ms, o.text, o.token_id) for o in result.outputs if o.kind == "token"] == [
        (26, "a\nc", None), (57, "a\nc", 7),
    ]
    assert result.elapsed_ms == 100


def test_cancel_during_decode_then_resume_at_equal_timestamp_in_arrival_order():
    trace = [
        Message("text", "old"), Cancel(2), Frame("b", 2, 2),
        Message("text", "new", 2), Message("text", "extra", 2),
    ]
    result = replay_skydive(Readout(), trace)
    cancelled, token, done = result.outputs
    assert cancelled.at_ms == 2 and cancelled.reason == "cancel"
    assert (token.text, token.token_id, token.at_ms) == ("new\nextra", 2, 20)
    assert done.version == token.version == result.version
    assert result.metrics.cancellations == 1


def test_guard_only_wakes_on_fresh_capture_or_timeout():
    class Proposal(Readout):
        def step(self, state):
            return Step(proposal=ToolProposal("hint"))

    events = [Message("text", "mark"), Frame("x", 1)]
    ready = replay_skydive(Proposal(), [*events, Frame("x", 1, 10), Frame("x", 1, 14)])
    assert [event.kind for event in ready.outputs] == ["waiting", "proposal", "done"]
    assert ready.elapsed_ms == 14 and ready.metrics.guard_wait_ms == 4
    assert ready.metrics.starts == ready.metrics.steps == ready.metrics.proposals == 1
    timed_out = replay_skydive(Proposal(), events, config=SkydiveConfig(proposal_timeout_ms=13))
    assert timed_out.outputs[-2].reason == "timeout"
    assert timed_out.elapsed_ms == 23 and timed_out.metrics.steps == 1
    aged_out = replay_skydive(Proposal(), events, config=SkydiveConfig(max_frame_age_ms=14))
    assert aged_out.outputs[-2].reason == "stale_frame"
    assert aged_out.elapsed_ms == 15 and aged_out.metrics.steps == 1


def test_replay_keeps_bounded_tail_and_skips_idle_gaps():
    trace = (Message("text", str(i), i * 1_000_000) for i in range(30))
    report = replay_skydive(Readout(), trace, config=SkydiveConfig(max_history=3))
    assert len(report.outputs) == 3 and report.outputs[-2].text.endswith("29")
    assert report.metrics.evicted_outputs == 57
    assert report.elapsed_ms == 29_000_010


def test_bad_trace_closes_even_during_simulated_prefill():
    model = Readout()
    with pytest.raises(ValueError, match="ordered"):
        replay_skydive(model, [Message("text", "a"), Cancel(3), Cancel(1)], prefill_ms=5)
    assert model.starts == model.closed == 1
    for options in ({"tick_ms": 0}, {"tick_ms": True}, {"prefill_ms": -1}):
        with pytest.raises(ValueError):
            replay_skydive(model, [], **options)
