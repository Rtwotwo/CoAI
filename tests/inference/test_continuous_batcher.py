"""Lifecycle, accounting and recovery checks for continuous generation."""

import math
from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation.prefill_inputs import encode_prompts, kv_bytes_per_token
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        return AutoModelForImageTextToText.from_config(AutoConfig.for_model("llama4")).eval()


def engine_for(model, **kwargs):
    return ContinuousBatcher(model, replace(ContinuousLimits(2 << 20), **kwargs))


def submit(engine, name, n=4, tokens=3, namespace="session"):
    engine.submit(name, [[41] * n], namespace=namespace, max_new_tokens=tokens, stop_token_ids=())


@pytest.mark.parametrize("key", ["max_kv_bytes", "max_active", "max_waiting", "max_waiting_bytes",
                                 "max_prefill_tokens", "max_decode_tokens", "block_size"])
def test_limits_require_real_positive_integers(key):
    for bad in (False, True, 0, -1, 0.2):
        with pytest.raises(ValueError):
            replace(ContinuousLimits(4096), **{key: bad})
    with pytest.raises(ValueError, match="resident"):
        ContinuousLimits(4096, resident_bytes=4096)


def test_exact_fit_and_same_iteration_replacement(model):
    unit = kv_bytes_per_token(model)
    engine = ContinuousBatcher(model, ContinuousLimits(max_kv_bytes=5 * unit, max_active=2))
    assert engine.idle and engine.step() == ()
    with pytest.raises(ValueError, match="KV budget"):
        submit(engine, "bad", 4, 3)
    submit(engine, "a", 4, 2)
    submit(engine, "b", 3, 3)
    assert [x.request_id for x in engine.step()] == ["a"]
    status = engine.info()
    assert status.active_kv_bytes == 5 * unit and status.used_kv_bytes == 4 * unit
    assert status.waiting == 1
    events = engine.step()
    assert [(v.request_id, v.finish_reason) for v in events] == [("a", "length"), ("b", None)]
    assert engine.last_step.decode_groups == (("a",),)
    assert engine.last_step.prefill_group == ("b",)
    assert engine.info().used_kv_bytes == 3 * unit
    assert engine.info().active_kv_bytes == 5 * unit
    assert engine.step()[0].index == 1
    assert engine.step()[0].index == 2
    assert engine.idle and engine.info().completed == 2
    assert engine.info().active_kv_bytes == engine.info().waiting_bytes == 0


def test_cancellation_releases_only_owned_state_and_preserves_reusable_prompts(model):
    engine = engine_for(model, max_active=1, resident_bytes=1 << 20)
    submit(engine, "a")
    submit(engine, "b")
    submit(engine, "c")
    assert engine.step()[0].matched_tokens == 0
    before = engine.info()
    assert engine.cancel("b") and not engine.cancel("b")
    assert engine.info().waiting_bytes * 2 == before.waiting_bytes
    assert engine.cancel("a")
    after = engine.info()
    assert after.active_kv_bytes == 0 and after.resident_bytes == before.resident_bytes > 0
    assert engine.step()[0].matched_tokens == 4
    assert engine.cancel("c")
    submit(engine, "foreign", namespace="elsewhere")
    assert engine.step()[0].matched_tokens == 0
    submit(engine, "d")
    assert engine.clear_namespace("session") == 1
    assert engine.info().active == 1 and engine.info().waiting_bytes == 0
    assert engine.clear_namespace("elsewhere") == 1
    assert engine.info().resident_bytes == 0 and engine.idle
    assert engine.info().cancelled == 5


def test_admission_rejects_duplicates_overflow_and_impossible_horizons(model):
    engine = engine_for(model, max_waiting=1, max_prefill_tokens=5, max_decode_tokens=7)
    with pytest.raises(ValueError, match="max_prefill"):
        submit(engine, "a", 6)
    with pytest.raises(ValueError, match="max_decode"):
        submit(engine, "a", 5, 4)
    with pytest.raises(ValueError, match="context"):
        submit(engine, "a", 5, 999)
    for bad in ("", " ", 3):
        with pytest.raises(ValueError):
            submit(engine, bad)
        with pytest.raises(ValueError):
            submit(engine, "x", namespace=bad)
    for bad in (False, -1, model.config.image_token_id, model.config.vocab_size):
        with pytest.raises((TypeError, ValueError)):
            engine.submit("x", [[41]], namespace="s", max_new_tokens=3, stop_token_ids=[bad])
    submit(engine, "s")
    with pytest.raises(BufferError):
        submit(engine, "t")
    for _ in range(2):
        with pytest.raises(ValueError, match="Duplicate"):
            submit(engine, "s")
        engine.step()
    assert engine.cancel("s")
    submit(engine, "s", tokens=1)
    event, = engine.step()
    assert event.index == 0 and event.finish_reason == "length" and event.gap_ms is None
    tiny = engine_for(model, max_waiting_bytes=8)
    with pytest.raises(BufferError, match="tensor"):
        submit(tiny, "a", n=1)
    assert tiny.idle


def test_anyres_limit_includes_expanded_image_and_last_input_column():
    # Variable aspect ratio changes the number of visible image positions.
    # Derive the exact boundary from processing, independent of patch size.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(991)
        cfg = AutoConfig.for_model("llava_next")
        model = AutoModelForImageTextToText.from_config(cfg).eval()
        row = [torch.rand(3, 16, 32), [41] * 12]
    prompt, = encode_prompts(cfg, [row])
    width = prompt["input_ids"].size(1)
    assert width > 12
    engine = engine_for(model, max_decode_tokens=width + 1)
    before = engine.info()
    with pytest.raises(ValueError, match="max_decode_tokens"):
        engine.submit("image", row, namespace="a", max_new_tokens=3)
    assert engine.idle and engine.info() == before
    engine.submit("image", row, namespace="a", max_new_tokens=2, stop_token_ids=())
    first, = engine.step()
    assert first.prompt_tokens == width
    assert engine.info().active_kv_bytes == (width + 1) * kv_bytes_per_token(model)
    last, = engine.step()
    assert last.index == 1 and last.finish_reason == "length"
    assert engine.idle and engine.info().active_kv_bytes == 0


def test_mutation_of_submitted_images_cannot_change_enqueued_work(model):
    image = torch.rand(3, 16, 32)
    original = image.clone()
    ids = [27, 28, 29]
    engine = engine_for(model, resident_bytes=1 << 20)
    engine.submit("a", [image, ids], namespace="s", max_new_tokens=1)
    image.fill_(0.1)
    ids[0] = 33
    first, = engine.step()
    engine.submit("b", [original, [27, 28, 29]], namespace="s", max_new_tokens=1)
    replay, = engine.step()
    assert first.token_id == replay.token_id
    assert replay.matched_tokens == first.prompt_tokens > 3
    assert engine.info().waiting_bytes == 0


def test_eos_is_inclusive_and_never_decoded_again(model):
    runner = engine_for(model)
    submit(runner, "probe", tokens=1)
    token = runner.step()[0].token_id
    runner.submit("stop", [[41] * 4], namespace="s", max_new_tokens=3, stop_token_ids=token)
    event, = runner.step()
    assert event.index == 0 and event.finish_reason == "eos" and event.token_id == token
    assert runner.idle and runner.step() == ()
    assert runner.info().completed == 2 and runner.info().active_kv_bytes == 0


def test_decode_error_does_not_publish_earlier_successful_groups(model, monkeypatch):
    runner = engine_for(model, max_decode_tokens=8)
    reference = engine_for(model, max_decode_tokens=8)
    for server in (runner, reference):
        submit(server, "a", 4, 4)
        submit(server, "b", 5, 4)
        server.step()
    before = runner.info()
    direct = model.decode
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected failure")
        return direct(*args, **kwargs)

    monkeypatch.setattr(model, "decode", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        runner.step()
    assert runner.info() == before
    for i in range(1, 4):
        actual, expected = runner.step(), reference.step()
        assert len(runner.last_step.decode_groups) == 2
        assert [e.index for e in actual] == [i, i]
        assert [e.logprob for e in actual] == [e.logprob for e in expected]
        assert [e.token_id for e in actual] == [e.token_id for e in expected]
    assert runner.idle


def test_commit_boundary_on_admission_error(model, monkeypatch):
    runner = engine_for(model, max_active=1)
    submit(runner, "a", tokens=2)
    submit(runner, "b", tokens=2)
    assert runner.step()[0].request_id == "a"

    def fail(**kwargs):
        with pytest.raises(RuntimeError, match="recursive"):
            runner.step()
        raise MemoryError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(model, "prefill", fail)
        with pytest.raises(AdmissionError) as err:
            runner.step()
    assert isinstance(err.value.__cause__, MemoryError)
    assert err.value.request_ids == ("b",)
    event, = err.value.events
    assert (event.request_id, event.index, event.finish_reason) == ("a", 1, "length")
    assert runner.info().active_kv_bytes == 0 and runner.info().waiting == 1
    assert runner.step()[0].request_id == "b"
    assert runner.step()[0].index == 1 and runner.idle


def test_model_boundary_and_reset(model):
    runner = engine_for(model, resident_bytes=1 << 20)
    submit(runner, "a")
    runner.step()
    model.train()
    with pytest.raises(ValueError, match="eval"):
        runner.step()
    model.eval()
    with torch.autocast("cpu"), pytest.raises(ValueError, match="autocast"):
        runner.step()
    with torch.no_grad():
        model.embedding.weight.add_(0.04)
    with pytest.raises(RuntimeError, match="reset"):
        runner.step()
    runner.reset()
    assert runner.idle and runner.info().resident_bytes == 0
    submit(runner, "a")
    event, = runner.step()
    assert event.matched_tokens == 0 and math.isfinite(event.logprob)


def test_strided_buckets_and_reordered_execution_keep_user_order(model):
    engine = engine_for(model, max_decode_tokens=12)
    for name, width in [("x", 8), ("y", 3), ("z", 4)]:
        submit(engine, name, width, 3)
    engine.step()
    result = engine.step()
    assert engine.last_step.decode_groups == (("y", "z"), ("x",))
    assert all(e.index == 1 and e.gap_ms >= 0 for e in result)
    assert [e.request_id for e in result] == ["x", "y", "z"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stream_ownership(model):
    engine = engine_for(model.cuda())
    submit(engine, "a")
    engine.step()
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="CUDA stream"):
        engine.step()
    assert engine.cancel("a")
