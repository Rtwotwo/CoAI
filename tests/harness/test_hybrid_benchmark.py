"""Reproduce request-level hybrid prefix latency and quality measurements.

https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
"""

import json
from dataclasses import replace

import pytest
import torch

from coai import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from coai.generation import MultimodalPrefixCache
from coai.harness import benchmark_hybrid_cache, break_even_repeats, build_hybrid_workload


def fixture():
    torch.manual_seed(8)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config())
    model.model.visual.eval()
    return model, build_hybrid_workload(model, context_tokens=32)


@pytest.mark.parametrize("direct,cold,hit,needed", [
    (10, 37, 1, 3), (10, 38, 1, 4), (10, 8, 1, 0), (10, 10, 10, 0),
    (10, 11, 10, None), (10, 11, 13, None), (10, 34, 9, 24),
])
def test_break_even_cost_model(direct, cold, hit, needed):
    assert break_even_repeats(direct, cold, hit) == needed


def test_invalid_timings():
    for duration in (float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError):
            break_even_repeats(1, 2, duration)


def test_replay_hit_accounting_accuracy_and_independent_stores():
    model, rows = fixture()
    result = benchmark_hybrid_cache(model, rows, block_sizes=(8,), repeats=2, atol=2e-4)
    assert model.training and not model.model.visual.training
    assert len(result.direct_ms) == len(rows)
    assert len(result.runs) == 3
    encoded = json.dumps(result.to_dict(), allow_nan=False)
    assert "pixel_values" not in encoded and "input_ids" not in encoded
    assert "isolated" not in encoded
    for run in result.runs:
        assert run.exact_hits + run.partial_hits + run.misses == len(rows)
        assert run.exact_hits == 3 and not run.evictions and run.first_repeat_ms is not None
        assert run.peak_cuda_extra_bytes is None
        assert run.peak_resident_bytes <= run.max_bytes + run.max_feature_bytes
        assert 0 < run.token_hit_fraction < 1
        assert run.trace_speedup == pytest.approx(result.direct_trace_ms / run.median_trace_ms)
        by_name = {r.name: r for r in run.requests}
        assert by_name["first"].matched_tokens == by_name["other_namespace"].matched_tokens == 0
        assert by_name["repeat"].matched_tokens == by_name["first"].valid_tokens
        assert by_name["repeat"].decoder_calls == by_name["video_repeat"].decoder_calls == 0
        assert by_name["timestamp_edit"].matched_videos == 0
        assert by_name["image_change"].matched_images == 0
        assert by_name["revisit"].matched_images == 2
        for request in run.requests:
            assert len(request.samples_ms) == 2
            assert request.accuracy.tokens == request.accuracy.greedy_matches == 3
            assert request.accuracy.max_error < 2e-4
        if run.policy == "adaptive":
            assert by_name["suffix_edit"].promotions == 1
            assert by_name["suffix_edit"].replayed_tokens > 0
            assert by_name["first"].decoder_calls == 1
        if run.policy == "media":
            assert by_name["first"].decoder_calls == 3


def test_eviction_does_not_confuse_warm_probe_with_measured_trace():
    model, rows = fixture()
    tiny = benchmark_hybrid_cache(
        model, rows[:3], policies=["adaptive"], block_sizes=[4], max_bytes=1, max_feature_bytes=0,
        repeats=1, max_prefill_tokens=8, atol=3e-5,
    ).runs[0]
    assert tiny.exact_hits == 0 and tiny.first_repeat_ms is None
    assert tiny.break_even_repeats is None and tiny.peak_resident_bytes == 0
    assert tiny.requests[0].decoder_calls > 1
    constrained = benchmark_hybrid_cache(
        model, rows, policies=["media"], block_sizes=[8], max_bytes=24000,
        max_feature_bytes=1400, repeats=1, atol=3e-5,
    ).runs[0]
    assert constrained.evictions > 0 and constrained.feature_evictions > 0
    assert constrained.evictions == sum(m.evictions for m in constrained.requests)


def test_report_observes_nonwinning_logit_errors_and_optional_strict_gate(monkeypatch):
    model, rows = fixture()
    original = MultimodalPrefixCache.prefill

    def corrupted(self, *args, **kwargs):
        data = original(self, *args, **kwargs)
        scores = data.logits.clone()
        scores[0, scores[0].argmin()] -= 1
        return replace(data, logits=scores)

    monkeypatch.setattr(MultimodalPrefixCache, "prefill", corrupted)
    options = dict(policies=["adaptive"], repeats=1)
    first = benchmark_hybrid_cache(model, rows[:1], **options).runs[0].requests[0]
    assert first.accuracy.logit_error > .99
    assert first.accuracy.greedy_matches == 3
    with pytest.raises(AssertionError, match="absolute tolerance"):
        benchmark_hybrid_cache(model, rows[:1], atol=1e-4, **options)
    assert model.training and not model.model.visual.training


def test_detect_recurrent_state_corruption_without_decoding(monkeypatch):
    model, rows = fixture()
    original = MultimodalPrefixCache.prefill

    def corrupted(self, *args, **kwargs):
        data = original(self, *args, **kwargs)
        data.cache.kv.layers[0]["memory"][0, 0, 1, 0] += .25
        return data

    monkeypatch.setattr(MultimodalPrefixCache, "prefill", corrupted)
    row = replace(rows[0], answer=rows[0].answer[:, :1])
    with pytest.raises(AssertionError, match="memory_error"):
        benchmark_hybrid_cache(model, [row], policies=["media"], repeats=1, atol=1e-4)


def test_reject_empty_duplicate_or_invalid_inputs():
    model, rows = fixture()
    for settings in ({"repeats": False}, {"policies": []}, {"block_sizes": (1, 1)},
                     {"policies": ["bad"]}, {"atol": float("nan")}, {"max_prefill_tokens": 2}):
        with pytest.raises(ValueError):
            benchmark_hybrid_cache(model, rows, **settings)
    row = rows[0]
    bad = dict(row.prompt, attention_mask=torch.zeros_like(row.prompt["input_ids"]))
    for requests in ([], [replace(row, prompt=bad)], [replace(row, namespace=" ")],
                     [replace(row, answer=torch.tensor([[model.config.image_token_id]]))]):
        with pytest.raises(ValueError):
            benchmark_hybrid_cache(model, requests)


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_cli_writes_a_finite_report_without_checkpoints(tmp_path, monkeypatch, family):
    from coai.harness import bench

    path = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["coai-bench", "hybrid-cache", "--tokens", "16",
                                    "--family", family, "--block", "8", "--policy", "adaptive", "--repeats", "1",
                                    "--output", str(path), "--atol", ".0001"])
    assert bench.main() == 0
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["random_weights"] and data["context_tokens"] == 16
    assert data["model_type"] == family and data["runs"][0]["block_size"] == 8
