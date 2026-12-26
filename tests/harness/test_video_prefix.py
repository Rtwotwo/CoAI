"""CPU regressions for causal frame boundaries, label alignment and physical KV reuse.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import json
import math

import pytest
import torch

from coai.harness.video_prefix import _trace, benchmark_video_prefix, main
from coai.models import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor
from coai.models.vision_language.smolvlm import SmolVLMForConditionalGeneration


@pytest.mark.parametrize("family,kv_heads", [("smolvlm", 2), ("idefics3", 4)])
def test_edits_and_chronological_windows(family, kv_heads):
    rng = torch.random.get_rng_state()
    report = benchmark_video_prefix(
        family=family, frames=5, windows=3, stride=2, text_length=8, answer_length=5,
        decode_chunk_size=2, max_bytes=1 << 20, max_feature_bytes=1 << 16,
    )
    assert torch.equal(rng, torch.random.get_rng_state())
    json.dumps(report, allow_nan=False)
    assert report["position_bucket_policy"] == "legacy"
    steps = {s["name"]: s for s in report["steps"]}
    summary = report["summary"]
    assert len(steps) == summary["requests"] == 10
    assert summary["checked_labels"] == 50
    assert summary["prefix"]["evictions"] == summary["features"]["evictions"] == 0
    usage = {name: s["usage"] for name, s in steps.items()}
    assert usage["cold"]["projection_misses"] == 5
    for name in ("exact_repeat", "restore"):
        assert usage[name]["computed_tokens"] == steps[name]["encoded_frames"] == 0
        assert usage[name]["projection_hits"] == 0
    assert usage["new_question"]["matched_frames"] == 5
    assert usage["new_question"]["computed_tokens"] == 3
    assert usage["edit_last"]["matched_frames"] == 4
    assert usage["edit_last"]["projection_misses"] == 1
    assert usage["edit_first"]["matched_frames"] == 0
    assert usage["edit_first"]["projection_hits"] == 4
    assert usage["duplicate_frame"]["coalesced_frames"] == 1
    assert steps["duplicate_frame"]["encoded_frames"] == 1
    assert usage["swap_frames"]["matched_frames"] == 0
    assert usage["swap_frames"]["projection_hits"] == 5
    for i in (1, 2):
        name = f"window_{i}"
        assert steps[name]["window_start"] == 2 * i
        assert usage[name]["matched_frames"] == 0
        assert usage[name]["projection_hits"] == 3
        assert usage[name]["projection_misses"] == 2

    # Two layers, K and V, grouped heads, width 16 and four-byte elements.
    per_slot = 2 * 2 * kv_heads * 16 * 4
    width = 1 + 8 + 3 * 4 + 5 * 4 + 3
    assert usage["cold"]["resident_kv_bytes"] == usage["exact_repeat"]["resident_kv_bytes"] == width * per_slot
    assert summary["direct_kv_bytes"] - summary["computed_kv_bytes"] == summary["skipped_kv_projection_bytes"]
    for step in steps.values():
        u, kv, checks = step["usage"], step["kv"], step["checks"]
        assert u["prompt_tokens"] == u["matched_tokens"] + u["computed_tokens"] == width
        assert u["prefix_bytes"] == u["resident_kv_bytes"] + u["boundary_bytes"]
        assert kv["direct_kv_bytes"] == width * per_slot
        assert kv["computed_kv_bytes"] == u["computed_tokens"] * per_slot
        assert kv["skipped_kv_projection_bytes"] == u["matched_tokens"] * per_slot
        assert kv["direct_storage_bytes"] == kv["issued_storage_bytes"] == width * per_slot
        assert checks["final_tokens"] == width + 5 and checks["layers"] == 2
        assert checks["labels"] == 5
        assert checks["answer_loss"] == pytest.approx(checks["teacher_loss"], abs=1e-5)
        assert set(checks["final_kv_error"]) == {"key", "value"}
        assert step["direct_prefill_ms"][0] > 0 and step["cached_prefill_ms"][0] > 0
    assert summary["max_logit_error"] < 1e-5 and summary["max_kv_error"] < 1e-5


def test_budget_eviction_and_real_vision_work_without_projection_store():
    args = dict(frames=4, windows=2, text_length=7, block_size=8, answer_length=1)
    small = benchmark_video_prefix(**args, max_bytes=21000, max_feature_bytes=2048)
    summary = small["summary"]
    assert summary["prefix"]["evictions"] > 0 and summary["features"]["evictions"] > 0
    assert all(s["usage"]["prefix_bytes"] <= 21000 and s["usage"]["feature_bytes"] <= 2048
               for s in small["steps"])
    off = benchmark_video_prefix(**args, max_bytes=1, max_feature_bytes=0)
    assert off["summary"]["peak_resident_bytes"] == off["summary"]["matched_tokens"] == 0
    for step in off["steps"]:
        assert step["encoded_frames"] == 4
        assert step["usage"]["projection_misses"] == step["usage"]["projection_hits"] == 0
        assert step["kv"]["skipped_kv_projection_bytes"] == 0


def test_lower_precision_projection_bypass_and_partial_reuse():
    report = benchmark_video_prefix(
        dtype="bfloat16", frames=4, windows=2, stride=2, text_length=63, position_bucket_policy="clamped_fp32",
        max_feature_bytes=1, max_bytes=1 << 20, answer_length=3, decode_chunk_size=2,
    )
    assert report["summary"]["features"]["bypasses"] > 0
    assert report["summary"]["checked_labels"] == 27
    assert report["steps"][3]["usage"]["matched_frames"] == 3
    assert report["steps"][3]["kv"]["computed_kv_bytes"] == 7 * 256


def test_reproducible_labels_match_native_loss_and_window_order():
    config = AutoConfig.for_model("smolvlm")
    processor = SmolVLMProcessor(config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        model = AutoModelForImageTextToText.from_config(config).eval()
    options = dict(frames=4, windows=2, stride=1, text_length=2, answer_length=3, seed=31)
    rows = list(_trace(processor, torch.device("cpu"), **options))
    _, start, prompt, teacher, answer = rows[-1]
    assert start == 1
    assert torch.equal(rows[0][2]["pixel_values"][:, 1:], prompt["pixel_values"][:, :-1])
    assert torch.equal(rows[0][-1], answer)
    labels = torch.full_like(teacher["input_ids"], -100)
    labels[:, -3:] = answer
    with torch.no_grad():
        native_loss = model.loss(**teacher, labels=labels).item()
    report = benchmark_video_prefix(**options)
    assert report["steps"][-1]["checks"]["answer_loss"] == pytest.approx(native_loss, abs=1e-5)


def test_final_kv_corruption_cannot_pass_logit_check(monkeypatch):
    original = SmolVLMForConditionalGeneration.decode

    def corrupt(self, tokens, cache):
        logits, state = original(self, tokens, cache)
        if tokens.size(1) == 1:  # Only the incremental path.
            state.kv.layers[-1]["value"][0, 0, -1, 0] += 1.
        return logits, state

    monkeypatch.setattr(SmolVLMForConditionalGeneration, "decode", corrupt)
    with pytest.raises(AssertionError, match="final layer 1 value"):
        benchmark_video_prefix(frames=2, windows=1, answer_length=2)


def test_bad_prompt_supervision_is_rejected(monkeypatch):
    original = SmolVLMProcessor.__call__

    def corrupt(self, *args, **kwargs):
        batch = original(self, *args, **kwargs)
        if "labels" in batch:
            batch["labels"][0, 0] = 1
        return batch

    monkeypatch.setattr(SmolVLMProcessor, "__call__", corrupt)
    with pytest.raises(AssertionError, match="answer-only"):
        benchmark_video_prefix(frames=2, windows=1)


@pytest.mark.parametrize("options", [
    {"family": "other"}, {"device": "meta"}, {"dtype": "float64"}, {"repeats": 0},
    {"frames": 1}, {"frames": 4, "stride": 4}, {"text_length": -1}, {"answer_length": 0},
    {"max_bytes": 0}, {"max_feature_bytes": -1}, {"max_tokens": 24}, {"decode_chunk_size": 0},
    {"position_bucket_policy": "unknown"}, {"windows": 0}, {"seed": -1},
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        benchmark_video_prefix(**options)


def test_cli_replays_independent_cold_stores(capsys):
    assert main(["--family", "idefics3", "--frames", "3", "--stride", "1", "--windows", "2",
                 "--text-length", "0", "--answer-length", "2", "--repeats", "2",
                 "--position-bucket-policy", "legacy_fp32", "--max-feature-bytes", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "coai.video_prefix.v1"
    assert report["position_bucket_policy"] == "legacy_fp32"
    assert report["summary"]["features"]["bypasses"] > 0
    assert report["steps"][0]["usage"]["matched_tokens"] == 0
    for path in ("direct", "cached"):
        samples = [s[f"{path}_prefill_ms"] for s in report["steps"]]
        assert all(len(pair) == 2 for pair in samples)
        expected = sum(sum(pair) for pair in samples) / 2
        assert math.isclose(report["summary"][f"median_{path}_trace_ms"], expected)
