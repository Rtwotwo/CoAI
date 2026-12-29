"""Control tests for packed KV ownership, replay and attribution boundaries."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Gemma3Processor, LoopVLProcessor, Qwen3VLProcessor
from coai.cache_utils import DecoderCache
from coai.generation import MultimodalPrefixCache
from coai.generation.prefix import profile_prefix
from coai.generation.prefix.profiling import phase
from coai.generation.prefix.store import _planes
from coai.harness import MultimodalHarness
from coai.harness.kv.prefix_benchmark import benchmark_prefix, compare_prefix


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_exclusive_durations_and_context_cleanup(monkeypatch):
    ticks = iter((10, 20, 30, 40, 50, 60))
    monkeypatch.setattr("coai.generation.prefix.profiling.perf_counter_ns", lambda: next(ticks))
    with profile_prefix("cpu") as trace:
        with phase("plan"):
            with phase("fingerprint"):
                pass
        with pytest.raises(RuntimeError, match="nested"):
            with profile_prefix("cpu"):
                pass
    assert trace.nanoseconds == {"request": 20, "plan": 20, "fingerprint": 10}
    assert trace.total_ms == 50 / 1e6
    assert trace.calls == {"request": 1, "plan": 1, "fingerprint": 1}
    with phase("outside"):
        pass


def test_trace_context_does_not_leak_to_other_callers():
    def once(name):
        with profile_prefix("cpu") as nested:
            with phase(name):
                pass
        return nested.calls

    with profile_prefix("cpu") as parent:
        with ThreadPoolExecutor(max_workers=2) as executor:
            calls = list(executor.map(once, ["one", "two"]))
    assert calls == [{"request": 1, "one": 1}, {"request": 1, "two": 1}]
    assert parent.calls == {"request": 1}
    with pytest.raises(ValueError):
        with profile_prefix("cpu"):
            raise ValueError("abort")
    assert once("retry") == {"request": 1, "retry": 1}


@pytest.mark.parametrize("kind", ("width", "dtype", "state", "short"))
def test_mixed_projections_keep_native_storage(kind):
    key = torch.randn(1, 2, 5, 4)
    layer = {"key": key, "value": key.clone()}
    other = dict(layer)
    if kind == "dtype":
        other["key"] = key.half()
    if kind == "state":
        other["gate"] = key
    if kind == "short":
        other["value"] = key[:, :, -1:]
    if kind == "width":
        other["value"] = key[..., :2]
    assert _planes(DecoderCache(object(), 5, 1, (layer, other))) is None


@pytest.mark.parametrize("family", ("gemma3", "loopvl", "qwen3_vl"))
@pytest.mark.parametrize("device", DEVICES)
def test_hot_and_cold_snapshots_are_independent(family, device):
    torch.manual_seed(123)
    cfg = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    factory = dict(gemma3=Gemma3Processor, loopvl=LoopVLProcessor, qwen3_vl=Qwen3VLProcessor)
    pack = factory[family](cfg)
    image = torch.randn(3, 16, 16, device=device)
    harness = MultimodalHarness(model)
    cache = MultimodalPrefixCache(model, max_bytes=1 << 21, max_feature_bytes=1 << 16, block_size=4)
    question = [6] * 37
    prompt = (pack([[[2], image, question]], device=device) if family == "qwen3_vl"
              else pack([question], images=[[image]], device=device))

    def run():
        return harness.prepare(prompt, prefix_cache=cache, namespace="red")

    with profile_prefix(device) as first:
        cold = run()
    assert first.calls["vision"] == 1 and first.calls["insert"] == 1
    assert "materialize" not in first.calls
    cold.cache.kv.layers[0]["key"].zero_()
    with profile_prefix(device) as repeated:
        warm = run()
    assert "decoder" not in repeated.calls and "vision" not in repeated.calls
    assert repeated.calls["materialize"] == 1
    assert repeated.calls["fingerprint"] > 0
    assert warm.reuse.computed_tokens == 0
    compare_prefix(model, prompt, warm)
    before = warm.cache.kv.layers[0]["value"].clone()
    warm.cache.kv.layers[0]["key"].fill_(4)
    torch.testing.assert_close(warm.cache.kv.layers[0]["value"], before)
    compare_prefix(model, prompt, run())
    if family == "gemma3":
        for layer in warm.cache.kv.layers:
            for value in layer.values():
                assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
    else:
        layer = warm.cache.kv.layers[0]
        assert layer["value"].untyped_storage().data_ptr() == layer["key"].untyped_storage().data_ptr()
    with pytest.raises(ValueError):
        MultimodalPrefixCache(model, max_bytes=7, packed_kv=1)


@pytest.mark.parametrize("family", ("loopvl", "gemma3"))
def test_warm_plans_validate_host_metadata(family):
    cfg = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    store = MultimodalPrefixCache(model, max_bytes=1 << 20)
    processor = (Gemma3Processor if family == "gemma3" else LoopVLProcessor)(cfg)
    batch = processor([[3, 4], [4, 5]], images=[[torch.randn(3, 16, 16)], []])
    store.prefill(batch, namespace="red")
    for name in ("attention_mask", "token_type_ids", "input_ids"):
        changed = batch[name].long().clone()
        changed[0, -1] = 1000
        with pytest.raises(ValueError):
            store.prefill(dict(batch, **{name: changed}), namespace="red")
    out = store.prefill(batch, namespace="red")
    assert out.usage.computed_tokens == 0


@pytest.mark.parametrize("family,frames", [("gemma3", 0), ("loopvl", 0), ("qwen3_vl", 5)])
def test_replay_no_contamination(family, frames):
    report = benchmark_prefix(family=family, frames=frames, text_length=17, image_size=16, block_size=4,
                              warmup=1, repeats=2, profile=True)
    json.dumps(report, allow_nan=False)
    for case, result in report["transitions"].items():
        assert result["verification"]["usage"] == result["separate_verification"]["usage"]
        for source in ("fresh", "cached", "separate_kv", "traced_total"):
            assert len(result[source]["milliseconds"]) == 2
        for index, duration in enumerate(result["traced_total"]["milliseconds"]):
            parts = sum(phase["milliseconds"][index] for phase in result["phases"].values())
            assert parts == pytest.approx(duration)
        assert ("vision" in result["phases"]) == (case == "cold")
        assert ("decoder" in result["phases"]) == (case != "identical")
        assert (result["verification"]["computed_tokens"] == 0) == (case == "identical")
    if frames:
        check = report["checks"]["different_timestamp"]["usage"]
        assert check["projected_hits"] == 1 and check["matched_videos"] == (0,)
        assert report["checks"]["different_question"]["usage"]["matched_videos"] == (1,)


def test_reject_unsupported_transitions():
    with pytest.raises(ValueError):
        benchmark_prefix(family="paligemma", profile=True)
    with pytest.raises(ValueError):
        benchmark_prefix(family="gemma3", frames=7)
