"""Vision stream integration with native models, interruptions and KV replay."""

import asyncio
from threading import Event

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor
from coai.harness import LocalStreamAdapter, SkydiveHarness, benchmark_live


@pytest.mark.parametrize("family", ["smolvlm", "internvl", "mistral3", "ministral3_vl", "llava", "llava_next", "idefics3",
                                    "gemma3", "loopvl", "paligemma", "mllama"])
def test_latest_frame_replay(family):
    report = benchmark_live(family, new_tokens=3, repeats=1)
    assert report.direct.starts == 6 and report.direct.interruptions == 2
    assert report.direct.frame_keys == ("A", "A", "C", "C", "A", "C")
    assert report.direct.coalesced_frames == report.direct.duplicate_frames == 1
    assert report.direct.output[-1] == report.direct.output[3]
    assert tuple(map(len, report.direct.output)) == (1, 1, 3, 3, 3, 3)
    if family == "mllama":
        assert report.reuse is report.median_speedup is None
    else:
        assert report.matches == report.compared == 14
        assert report.reuse.matched_tokens > 0
        assert report.reuse.resident_bytes > 0
        assert report.median_speedup > 0


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("tiled", [False, True])
def test_replace_image_while_model_is_in_flight(phase, tiled):
    """Pause a real transformer's return path until a newer input wins."""
    torch.manual_seed(147)
    from coai import LlavaNextProcessor
    from coai.generation import MultimodalPrefixCache

    cfg = AutoConfig.for_model("llava_next" if tiled else "smolvlm")
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    processor = (LlavaNextProcessor if tiled else SmolVLMProcessor)(cfg)
    pack = lambda snapshot: processor([[snapshot.frame.payload, [5, 3, 7]]])
    initialized, resume = Event(), Event()
    retained = []

    class Barrier(LocalStreamAdapter):
        def delay(self):
            if not initialized.is_set():
                initialized.set()
                if not resume.wait(timeout=20):
                    raise AssertionError("No frame arrived")

        def start(self, snapshot):
            state = super().start(snapshot)
            if phase == "prefill":
                self.delay()
            return state

        def step(self, state):
            result = super().step(state)
            if phase == "decode":
                self.delay()
            return result

        def close(self, state):
            super().close(state)
            retained.append(state)

    async def run():
        options = {}
        if tiled:
            first = torch.rand(3, 32, 32)
            second = first.clone()
            second[:, 1:5, 2:6].neg_()
            store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_tile_bytes=1 << 18)
            options = dict(prefix_cache=store, namespace="trace")
        else:
            first, second = torch.rand(2, 3, 16, 16)
        adapter = Barrier(model, pack, max_new_tokens=2, eos_token_ids=[], **options)
        with SkydiveHarness(adapter) as live:
            live.frame("old", first)
            live.text("describe")
            attempt = asyncio.create_task(live.atick())
            try:
                assert await asyncio.to_thread(initialized.wait, 20)
                live.frame("new", second)
            finally:
                resume.set()
            assert not any(event.kind == "token" for event in await attempt)
            tokens = []
            while live.pending:
                for event in await live.atick():
                    if event.kind == "token":
                        assert live.is_current(event)
                        assert event.frame_key == "new"
                        assert event.frame_at_ms is not None
                        tokens.append(event.token_id)
            assert live.metrics.stale_prefills == int(phase == "prefill")
            assert live.metrics.stale_steps == int(phase == "decode")
        actual = model.generate(**processor([[second, [5, 3, 7]]]), max_new_tokens=2, eos_token_id=[])
        assert tokens == actual[0, -2:].tolist()
        assert len(retained) == 2 and all(s.closed and s.cache is None for s in retained)
        if tiled:
            assert [state.prefix_usage.tile_misses for state in retained] == [5, 2]
            assert retained[-1].prefix_usage.tile_hits == 3
            assert retained[-1].prefix_usage.matched_images == (0,)
            assert store.tile_info().tiles == 7

    asyncio.run(run())


def test_interrupted_tile_trace_drops_frame_before_projection():
    trace = benchmark_live("llava_next", local_edits=True, tile_bytes=1 << 18, repeats=1)
    assert trace.matches == trace.compared == 18 and trace.direct.output == trace.reuse.output
    assert trace.direct.tile_bytes == 0 and trace.reuse.tile_bytes > 0
    assert trace.reuse.interruptions == 2 and trace.reuse.coalesced_frames == 1
    assert trace.reuse.tile_misses == 7 and trace.reuse.tile_hits == 3
    assert trace.reuse.coalesced_tiles == 0
    with pytest.raises(ValueError, match="require llava_next"):
        benchmark_live("llava", local_edits=True)


def test_invalid_live_dimensions():
    for options in ({"new_tokens": 1}, {"cache_bytes": 0}, {"feature_bytes": -1}, {"repeats": 0}):
        with pytest.raises(ValueError):
            benchmark_live("smolvlm", **options)
