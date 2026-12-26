"""Offline contract, invalidation and proposal-safety checks."""

import gc
from weakref import ref

import pytest

from coai.harness.skydive import (
    Cancel, Frame, Message, SkydiveConfig, SkydiveHarness, Snapshot, Step, ToolProposal,
)


class Decoder:
    def __init__(self, *steps):
        self.steps = steps or (Step(1, "a"), Step(2, "b", done=True))
        self.snapshots = []
        self.closed = []

    def start(self, snapshot):
        self.snapshots.append(snapshot)
        return snapshot.response_id, iter(self.steps)

    def step(self, state):
        return next(state[1])

    def close(self, state):
        self.closed.append(state[0])


def kinds(outputs):
    return [output.kind for output in outputs]


def test_frame_text_and_asr_interruptions_use_the_latest_complete_snapshot():
    model = Decoder()
    with SkydiveHarness(model, clock_ms=lambda: 20) as h:
        assert h.frame("original", object(), at_ms=1)
        assert not h.pending and not h.tick()
        h.submit(Message("text", "describe", 2))
        first, = h.tick()
        assert first.text == "a" and h.is_current(first)

        h.asr("red", segment_id="s", at_ms=3, final=False)
        assert not h.is_current(first)
        cancelled, partial = h.tick()
        assert (cancelled.kind, cancelled.response_id, cancelled.reason) == ("cancelled", 1, "asr")
        assert partial.response_id == 2 and partial.version > first.version
        assert model.snapshots[-1].text == "describe\nred"

        h.asr("blue", segment_id="s", at_ms=4)
        assert not h.asr("late", segment_id="s", at_ms=5, final=False)
        assert not h.asr("older", segment_id="t", at_ms=3)
        payload = object()
        h.frame("latest", payload, at_ms=12)
        assert not h.frame("out-of-order", object(), at_ms=11)
        h.text("please")
        cancelled, token = h.tick()
        assert cancelled.response_id == 2 and token.response_id == 3
        assert model.snapshots[-1] == Snapshot(
            h.version, 3,
            (Message("text", "describe", 2), Message("asr", "blue", 4, "s"), Message("text", "please", 20)),
            Frame("latest", payload, 12),
        )
        assert model.snapshots[-1].frame.payload is payload
        assert model.snapshots[-1].text == "describe\nblue\nplease"
        assert kinds(h.tick()) == ["token", "done"]
        assert model.closed == [1, 2, 3]
        assert h.metrics.ignored_inputs == 3
        assert not h.pending


def test_same_key_refresh_and_proactive_wakeup():
    model = Decoder()
    with SkydiveHarness(model, clock_ms=lambda: 12) as h:
        h.submit(Message("text", "watch", 0))
        h.frame("a", 1, at_ms=1)
        first, = h.tick()
        h.frame("a", 1, at_ms=6)
        assert h.version == first.version
        assert h.tick()[-1].reason == "eos"
        h.frame("a", 1, at_ms=8)
        assert h.tick() == ()
        h.frame("b", 2, at_ms=9)
        h.frame("c", 3, at_ms=10)
        new, = h.tick()
        assert not h.is_current(first) and h.is_current(new)
        assert new.response_id == 2
        assert model.snapshots[-1].frame.key == "c"
        assert h.metrics.duplicate_frames == 2
        assert h.metrics.coalesced_frames == h.metrics.proactive_starts == 1
        h.frame("d", 4, at_ms=12)
        cancelled, replacement = h.tick()
        assert cancelled.reason == "frame" and replacement.response_id == 3
    assert model.closed == [1, 2, 3]


def test_passive_mode_still_replaces_an_inflight_response():
    model = Decoder()
    with SkydiveHarness(model, SkydiveConfig(proactive=False)) as h:
        h.text("watch")
        h.tick()
        h.frame("a", 1)
        assert kinds(h.tick()) == ["cancelled", "token"]
        h.tick()
        h.frame("b", 2)
        assert not h.pending
        assert h.tick() == () and h.metrics.starts == 2


def test_rate_limit_never_keeps_old_tokens_current():
    now = 0
    with SkydiveHarness(Decoder(), SkydiveConfig(min_frame_interval_ms=25), clock_ms=lambda: now) as h:
        h.text("start")
        old, = h.tick()
        now = 2
        h.frame("new", 1)
        assert not h.is_current(old)
        assert h.next_tick_ms == 2 and kinds(h.tick()) == ["cancelled"]
        assert h.next_tick_ms == 25 and h.pending and not h.tick()
        now = 25
        assert h.tick()[0].response_id == 2
        h.cancel()
        h.tick()
        assert h.next_tick_ms is None


def test_repeated_partial_advances_watermark_without_invalidating():
    with SkydiveHarness(Decoder(), clock_ms=lambda: 10) as h:
        h.asr("red", segment_id="s", at_ms=2, final=False)
        token, = h.tick()
        assert not h.asr("red", segment_id="s", at_ms=6, final=False)
        assert not h.asr("blue", segment_id="s", at_ms=4, final=True)
        assert h.is_current(token)
        assert h.asr("red", segment_id="s", at_ms=7, final=True)
        assert not h.is_current(token)


def test_cancel_disarms_watch_and_releases_private_state_only_once():
    model = Decoder()
    with SkydiveHarness(model, clock_ms=lambda: 20) as h:
        h.text("first")
        h.frame("initial", 1)
        token, = h.tick()
        h.cancel()
        assert not h.is_current(token)
        assert not h.submit(Message("text", "queued", 19))
        h.frame("next", 2)
        assert kinds(h.tick()) == ["cancelled"]
        assert not h.pending and model.closed == [1]
        h.text("second")
        h.tick()
        assert model.snapshots[-1].text == "second"
        h.submit(Cancel(20))
        h.cancel()
    h.close()
    assert model.closed == [1, 2]
    assert not h.pending
    with pytest.raises(RuntimeError, match="closed"):
        h.tick()
    with pytest.raises(RuntimeError, match="closed"):
        h.text("after close")


def test_bounded_history_prompt_and_per_response_step_budget():
    model = Decoder()
    config = SkydiveConfig(max_messages=2, max_history=2, max_steps=1, max_chars=4)
    with SkydiveHarness(model, config) as h:
        for i in range(20):
            h.text(str(i))
            token, done = h.tick()
            assert token.token_id == 1 and done.reason == "limit"
        assert model.snapshots[-1].text == "18\n19"
        assert h.metrics.evicted_messages == 18
        assert h.metrics.evicted_outputs == 38
        assert h.history == (token, done)
        assert h.metrics.tokens == h.metrics.completed == 20
        with pytest.raises(ValueError, match="oversized"):
            h.text("12345")
        stats = h.metrics
        stats.tokens = 0
        assert h.metrics.tokens == 20


def test_only_active_and_latest_payload_survive_a_frame_burst():
    class Payload:
        pass

    class Stateless:
        def start(self, snapshot):
            return snapshot.frame.payload

        def step(self, state):
            return Step(1)

        def close(self, state):
            pass

    refs = []
    with SkydiveHarness(Stateless()) as h:
        h.text("watch")
        for i in range(100):
            payload = Payload()
            refs.append(ref(payload))
            h.frame(str(i), payload)
            if i == 0:
                h.tick()
        del payload
        gc.collect()
        assert [i for i, item in enumerate(refs) if item() is not None] == [0, 99]
        h.tick()
        gc.collect()
        assert [i for i, item in enumerate(refs) if item() is not None] == [99]
    gc.collect()
    assert not any(item() is not None for item in refs)
    assert h.history


PROPOSAL = ToolProposal("highlight", '{"area":"preview"}')


def test_strictly_newer_confirmation_no_duplicate_publication_or_expired_reuse():
    model = Decoder(Step(proposal=PROPOSAL))
    now = 4
    with SkydiveHarness(model, SkydiveConfig(max_frame_age_ms=8), clock_ms=lambda: now) as h:
        h.text("mark")
        h.frame("a", 1, at_ms=3)
        waiting, = h.tick()
        assert waiting.kind == "waiting" and waiting.proposal is None
        assert model.closed == [1]
        h.frame("a", 1, at_ms=4)
        assert not h.tick()
        now = 7
        h.frame("a", 1, at_ms=6)
        proposal, done = h.tick()
        assert proposal.kind == "proposal" and proposal.proposal == PROPOSAL
        assert proposal.frame_at_ms == 6 and proposal.frame_key == "a"
        assert h.is_current(proposal)
        assert done.reason == "proposal" and not h.tick()
        assert h.metrics.proposals == 1 and h.metrics.guard_wait_ms == 3
        now = 15
        assert not h.is_current(proposal)
        h.frame("a", 1)
        assert not h.is_current(proposal)


@pytest.mark.parametrize("reason", ["missing_frame", "stale_frame", "partial_asr", "timeout"])
def test_fail_closed_guard(reason):
    model = Decoder(Step(proposal=PROPOSAL))
    now = 20
    config = SkydiveConfig(max_frame_age_ms=10, proposal_timeout_ms=5)
    with SkydiveHarness(model, config, clock_ms=lambda: now) as h:
        if reason == "partial_asr":
            h.asr("maybe", segment_id="s", at_ms=20, final=False)
        else:
            h.text("mark")
        if reason != "missing_frame":
            h.frame("a", 1, at_ms=9 if reason == "stale_frame" else 20)
        if reason == "timeout":
            assert kinds(h.tick()) == ["waiting"]
            now = 25
            h.frame("a", 1)
        rejected, done = h.tick()
        assert (rejected.kind, rejected.reason, done.reason) == ("rejected", reason, "rejected")
        assert all(out.proposal is None for out in h.history)
        assert h.metrics.rejected == 1 and not h.pending


@pytest.mark.parametrize("event", [Message("text", "stop", 1), Frame("other", 2, 1), Cancel(1)])
def test_new_input_invalidates_pending_proposal(event):
    model = Decoder(Step(proposal=PROPOSAL))
    now = 0
    with SkydiveHarness(model, clock_ms=lambda: now) as h:
        h.text("mark")
        h.frame("a", 1)
        assert kinds(h.tick()) == ["waiting"]
        now = 1
        h.submit(event)
        h.frame("a", 1)
        assert h.tick()[0].kind == "cancelled"
        assert all(out.proposal is None for out in h.history)
        assert h.metrics.rejected == 1


@pytest.mark.parametrize("bad", [Step(), Step(-1), Step(text="abcdef"), Step(proposal=ToolProposal(""))])
def test_invalid_step_releases_state_without_publishing(bad):
    model = Decoder(bad)
    with SkydiveHarness(model, SkydiveConfig(max_chars=5)) as h:
        h.text("hi")
        with pytest.raises(ValueError):
            h.tick()
        assert not h.pending and not h.history
    assert model.closed == [1]


@pytest.mark.parametrize("event", [
    Frame("", None), Frame("bad", 1, -1), Message("asr", "x"), Message("text", "x", final=False),
    Message("text", " "), Message("text", "future", 11), Cancel(True),
])
def test_reject_invalid_input_before_changing_state(event):
    with SkydiveHarness(Decoder(), clock_ms=lambda: 10) as h:
        with pytest.raises(ValueError):
            h.submit(event)
        assert h.version == 0 and not h.pending


@pytest.mark.parametrize("options", [
    {"max_history": 0}, {"max_steps": False}, {"proactive": 1}, {"max_frame_age_ms": -1},
    {"min_frame_interval_ms": -1},
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        SkydiveConfig(**options)
