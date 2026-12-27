"""Audit true hybrid replay work, resident byte charges and private branches."""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_hybrid_pressure, hybrid_pressure
from coai.inference import QwenVLBatcher


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_media_forks_diverge_without_stale_states(family):
    rng = torch.get_rng_state()
    data = benchmark_hybrid_pressure(family=family, length=32, max_prefill_tokens=16)
    assert torch.equal(rng, torch.get_rng_state())
    assert data["family"] == family and data["gpu"] is None
    assert len(data["turns"]) == 8
    assert data["schedule"] == [list(data["cases"])]
    geometry = data["geometry"]
    fixed = geometry["memory_bytes_per_row"] + geometry["conv_bytes_per_row"]
    assert fixed == 7488
    for name, case in data["cases"].items():
        assert name == "lru_" + case["checkpoint"]
        summary = case["summary"]
        turns = case["turns"]
        assert summary["decoder_calls"] == sum(len(t["call_lengths"]) for t in turns)
        assert summary["computed"] == sum(sum(t["call_lengths"]) for t in turns)
        assert turns[0]["matched"] == turns[3]["matched"] == (0, 0)
        assert turns[0]["vision_patches"] == turns[3]["vision_patches"] > 0
        assert turns[0]["projected_hits"] == turns[3]["projected_hits"] == 0
        if case["checkpoint"] in ("media", "terminal", "adaptive"):
            assert turns[1]["computed"] == turns[1]["vision_patches"] == 0
        for trace, step in zip(data["turns"], turns, strict=True):
            assert 0 <= step["replayed"] <= step["computed"]
            assert step["computed"] == sum(trace["lengths"]) - sum(step["matched"])
            assert step["recurrent_bytes"] == fixed * step["checkpoints"]
            assert step["attention_bytes"] % geometry["bytes_per_token"] == 0
            assert step["feature_bytes"] <= data["max_feature_bytes"]
            assert set(step["errors"]) == {"logits", "kv", "memory", "conv"}
            assert max(step["errors"].values()) < 3e-5
        branch = case["branch"]
        assert branch["child_recurrent_bytes"] == 3 * fixed
        assert branch["child_attention_bytes"] == sum(branch["visible"]) * geometry["bytes_per_token"]
        assert branch["resumed_positions"] == [p + 2 for p in branch["positions"]]
        assert set(branch["errors"]) == {"held", "pause", "fork", "parent", "resume"}
        assert branch["positions"][1] == branch["positions"][2] != branch["visible"][2]
        assert all(max(e.values()) < 3e-5 for e in branch["errors"].values())
        sample, = case["samples"]
        assert sum(sample["turn_ms"]) == sample["total_ms"] == case["median_ms"] > 0
        assert sample["max_extra_peak_bytes"] is None
    assert data["cases"]["lru_all"]["summary"]["replayed"] == 0
    assert data["cases"]["lru_adaptive"]["summary"]["promotions"] > 0
    assert data["cases"]["lru_terminal"]["summary"]["replayed"] > 0
    json.dumps(data, allow_nan=False)


def test_tiny_limit_bypasses_state_and_feature_storage():
    data = benchmark_hybrid_pressure(length=16, max_bytes=1, max_feature_bytes=0,
                                     max_prefill_tokens=None, eviction_policies=("lfu", "tlru"))
    total = sum(sum(t["lengths"]) for t in data["turns"])
    assert len(data["cases"]) == 8
    for case in data["cases"].values():
        assert case["summary"]["computed"] == total
        assert not case["summary"]["peak_resident_bytes"]
        assert case["summary"]["vision_patches"] > 0
        for t in case["turns"]:
            assert t["checkpoints"] == t["feature_bytes"] == t["replayed"] == 0
            assert not any(t["matched"])


@pytest.mark.parametrize("key", ["conv", "memory"])
def test_migrated_recurrent_corruption_is_detected_before_resume(monkeypatch, key):
    original = QwenVLBatcher.repack

    def corrupt(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        output.caches[0].kv.layers[0][key].add_(1.)
        return output

    monkeypatch.setattr(QwenVLBatcher, "repack", corrupt)
    with pytest.raises(AssertionError):
        benchmark_hybrid_pressure(length=16)


def test_incorrect_dispatch_counter_is_detected(monkeypatch):
    monkeypatch.setattr(hybrid_pressure._DecoderWork, "observe", lambda *args: None)
    with pytest.raises(AssertionError, match="decoder execution"):
        benchmark_hybrid_pressure(length=16)


@pytest.mark.parametrize("opts", [
    {"length": 0}, {"repeats": True}, {"seed": False}, {"max_bytes": -1},
    {"max_feature_bytes": -1}, {"threshold_tokens": 1.5}, {"max_prefill_tokens": 15},
    {"family": "qwen3_vl"}, {"device": "meta"}, {"device": "bad_device"},
    {"eviction_policies": []}, {"eviction_policies": ["lru", "lru"]}, {"eviction_policies": "fifo"},
])
def test_invalid_options(opts):
    with pytest.raises(ValueError):
        benchmark_hybrid_pressure(**opts)


def test_cli_rotates_cases_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    output = tmp_path / "hybrid.json"
    threads = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "hybrid-pressure", "--length", "16", "--eviction-policies", "fifo",
        "--repeats", "2", "--output", str(output),
    ])
    assert bench.main() == 0
    raw = output.read_bytes()
    report = json.loads(raw)
    assert report == json.loads(capsys.readouterr().out)
    first, second = report["schedule"]
    assert second == first[1:] + first[:1]
    for case in report["cases"].values():
        assert case["median_ms"] == median(s["total_ms"] for s in case["samples"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and output.read_bytes() == raw and torch.get_num_threads() == threads
