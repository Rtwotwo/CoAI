"""Force actual in-flight races with barriers, without timing-based pass criteria."""

import asyncio
from functools import partial
from threading import Event

import pytest

from coai.harness.skydive import SkydiveHarness, Step, ToolProposal


class Blocking:
    def __init__(self, stage):
        self.stage = stage
        self.loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.release = Event()
        self.closed = []
        self.snapshots = []
        self.steps = 0

    def block(self, stage):
        if self.stage == stage:
            self.loop.call_soon_threadsafe(self.entered.set)
            assert self.release.wait(5), "The producer could not update a busy decoder"

    def start(self, snapshot):
        self.snapshots.append(snapshot)
        self.block("start")
        return snapshot

    def step(self, state):
        self.steps += 1
        self.block("step")
        if state.response_id == 1:
            return Step(99, "obsolete", True, ToolProposal("obsolete"))
        return Step(state.frame.payload, state.text, True)

    def close(self, state):
        self.block("close")
        self.closed.append(state.response_id)


@pytest.mark.parametrize("stage", ["start", "step", "close"])
def test_nonblocking_updates_during_each_model_call(stage):
    async def exercise():
        model = Blocking(stage)
        async with SkydiveHarness(model, clock_ms=lambda: 100) as h:
            h.frame("0", 0, at_ms=0)
            h.asr("old", segment_id="word", at_ms=0, final=False)
            work = asyncio.create_task(h.atick())
            try:
                await asyncio.wait_for(model.entered.wait(), 5)
                with pytest.raises(RuntimeError, match="one tick"):
                    h.tick()
                for i in range(1, 101):
                    h.frame(str(i), i, at_ms=i)
                h.asr("new", segment_id="word", at_ms=99)
                h.text("direction")
                assert not work.done() and model.closed == []
            finally:
                model.release.set()
            cancelled, = await work
            assert cancelled.kind == "cancelled" and cancelled.response_id == 1
            assert model.closed == [1]
            assert h.metrics.stale_prefills == int(stage == "start")
            assert h.metrics.stale_steps == int(stage != "start")
            assert model.steps == int(stage != "start")
            assert all(not out.text and out.proposal is None for out in h.history)
            token, done = await h.atick()
            assert (token.token_id, token.text) == (100, "new\ndirection")
            assert done.reason == "eos" and h.is_current(token)
            assert h.metrics.coalesced_frames == 99
            assert h.metrics.starts == 2
        assert model.closed == [1, 2]

    asyncio.run(exercise())


def test_new_edit_after_worker_commit_before_async_delivery(monkeypatch):
    class OneToken:
        def start(self, snapshot):
            return snapshot

        def step(self, state):
            return Step(1, state.text, True)

        def close(self, state):
            pass

    async def exercise():
        with SkydiveHarness(OneToken()) as h:
            async def delayed_delivery(fn, *args):
                result = await asyncio.get_running_loop().run_in_executor(None, partial(fn, *args))
                h.text("edit")
                return result

            monkeypatch.setattr(asyncio, "to_thread", delayed_delivery)
            h.text("old")
            assert await h.atick() == ()
            assert h.history[0].text == "old" and not h.is_current(h.history[0])
            assert h.tick()[0].text == "old\nedit"

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel_task", [False, True])
def test_cancelling_inflight_token_suppresses_both_text_and_tool(cancel_task):
    async def exercise():
        model = Blocking("step")
        async with SkydiveHarness(model) as h:
            h.text("start")
            h.frame("a", 0)
            work = asyncio.create_task(h.atick())
            try:
                await asyncio.wait_for(model.entered.wait(), 5)
                if cancel_task:
                    work.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await work
                else:
                    h.cancel()
                assert h.metrics.cancellations == 1
                h.frame("b", 1)
            finally:
                model.release.set()
            if not cancel_task:
                cancelled, = await work
                assert cancelled.reason == "cancel" and not h.pending
        assert model.closed == [1]
        assert h.metrics.stale_steps == 1
        assert not any(out.text or out.proposal for out in h.history)
        assert h.metrics.starts == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("stage", ["start", "step", "close"])
def test_error_releases_successfully_started_state_once(stage):
    class Failing:
        closes = 0

        def start(self, snapshot):
            if stage == "start":
                raise RuntimeError(stage)
            return None

        def step(self, state):
            if stage == "step":
                raise RuntimeError(stage)
            return Step(1, "never publish", True)

        def close(self, state):
            self.closes += 1
            if stage == "close":
                raise RuntimeError(stage)

    model = Failing()
    with SkydiveHarness(model) as h:
        h.text("test")
        with pytest.raises(RuntimeError, match=stage):
            h.tick()
        assert not h.history and not h.pending
    assert model.closes == int(stage != "start")
