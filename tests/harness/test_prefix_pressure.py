"""End-to-end checks for prefix pressure across native video layouts."""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_prefix_pressure
from coai.harness import prefix_pressure
from coai.inference import QwenVLBatcher


@pytest.mark.parametrize("family", ["llava_next_video", "qwen2_5_vl", "qwen3_vl"])
def test_bounded_replay_preserves_users_and_surviving_answer_branches(family):
    rng = torch.get_rng_state()
    report = benchmark_prefix_pressure(family=family, length=24, budget_percent=(125,),
                                       threshold_tokens=16, repeats=1)
    assert torch.equal(rng, torch.get_rng_state())
    assert report["family"] == family and report["gpu"] is None
    budget, = report["budgets"]
    assert budget["max_bytes"] == report["model_kv_bytes"] * 125 // 100
    assert budget["max_feature_bytes"] == report["model_feature_bytes"]
    assert set(budget["policies"]) == {"lru", "fifo", "lfu", "tlru"}
    assert report["schedule"] == [list(budget["policies"])]
    for policy in budget["policies"].values():
        assert set(policy["branch"]) == {"source", "fork", "resume"}
        turns = policy["turns"]
        assert len(turns) == 12
        assert turns[0]["matched"] == turns[2]["matched"] == (0, 0)
        assert turns[0]["projected_hits"] == turns[2]["projected_hits"] == 0
        assert turns[0]["vision_patches"] == turns[2]["vision_patches"] > 0
        assert turns[1]["matched"] == turns[0]["lengths"]
        assert turns[1]["vision_patches"] == turns[1]["vision_calls"] == 0
        assert turns[0]["kv_bytes"] == report["model_kv_bytes"]
        assert turns[0]["feature_bytes"] == report["model_feature_bytes"]
        assert turns[3]["lengths"][0] == turns[0]["lengths"][0] + 8
        assert all(t["kv_bytes"] <= budget["max_bytes"] for t in turns)
        assert all(t["feature_bytes"] <= budget["max_feature_bytes"] for t in turns)
        assert all(max(t["errors"].values()) < 3e-5 for t in turns)
        assert all(max(err.values()) < 3e-5 for err in policy["branch"].values())
        summary = policy["summary"]
        assert summary["kv_evictions"] > 0 and summary["feature_evictions"] > 0
        work = [length - hit for t in turns for length, hit in zip(t["lengths"], t["matched"], strict=True)]
        assert summary["computed_tokens"] == sum(work)
        assert summary["max_uncached_tokens"] == max(work)
        assert summary["excess_tokens"] == sum(max(n - 16, 0) for n in work)
        assert summary["rows_over_threshold"] == sum(n > 16 for n in work)
        sample, = policy["samples"]
        assert len(sample["turn_ms"]) == len(turns)
        assert sum(sample["turn_ms"]) == policy["median_ms"] == sample["total_ms"] > 0
        assert sample["max_extra_peak_bytes"] is None
    json.dumps(report, allow_nan=False)


def test_disabled_residency_still_counts_actual_vision_execution():
    report = benchmark_prefix_pressure(family="qwen3_vl", length=16, budget_percent=[200],
                                       feature_percent=0, namespace_percent=0)
    for case in report["budgets"][0]["policies"].values():
        stats = case["summary"]
        assert stats["tokens"] == stats["computed_tokens"]
        assert stats["kv_evictions"] == stats["feature_evictions"] == 0
        assert stats["projected_hits"] == stats["projected_misses"] == 0
        assert all(t["kv_bytes"] == t["feature_bytes"] == 0 for t in case["turns"])
        assert all(t["vision_calls"] and t["vision_patches"] for t in case["turns"])


def test_incorrect_namespace_hit_fails_even_for_identical_outputs(monkeypatch):
    original = QwenVLBatcher.prefill_prepared

    def mix(self, data, *, namespace):
        return original(self, data, namespace="a" if namespace == "b" else namespace)

    monkeypatch.setattr(QwenVLBatcher, "prefill_prepared", mix)
    with pytest.raises(AssertionError, match="namespace"):
        benchmark_prefix_pressure(family="qwen3_vl", length=16, budget_percent=(300,))


def test_work_mismatch_in_timed_pass_cannot_be_published(monkeypatch):
    real = prefix_pressure._replay

    def divergent(*args, **kwargs):
        value = real(*args, **kwargs)
        if kwargs["timed"]:
            value[0][-1]["kv_evictions"] += 1
        return value

    monkeypatch.setattr(prefix_pressure, "_replay", divergent)
    with pytest.raises(AssertionError, match="Timed trace"):
        benchmark_prefix_pressure(family="llava_next_video", length=16, budget_percent=(75,))


@pytest.mark.parametrize("opts", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"length": 15}, {"repeats": True},
    {"seed": -2**63 - 1}, {"budget_percent": [True]}, {"budget_percent": []}, {"budget_percent": [0]},
    {"budget_percent": [10, 10]}, {"feature_percent": -1}, {"namespace_percent": 101},
    {"threshold_tokens": False}, {"namespace_percent": True},
])
def test_invalid_replays(opts):
    with pytest.raises(ValueError):
        benchmark_prefix_pressure(**opts)


def test_cli_replays_rotated_order_and_preserves_existing_reports(monkeypatch, tmp_path, capsys):
    output = tmp_path / "trace.json"
    previous = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "prefix-pressure", "--family", "qwen2_5_vl", "--length", "16",
        "--repeats", "2", "--budget-percent", "100", "--namespace-percent", "50",
        "--output", str(output),
    ])
    assert bench.main() == 0 and previous == torch.get_num_threads()
    raw = output.read_bytes()
    report = json.loads(raw)
    assert report == json.loads(capsys.readouterr().out)
    first, second = report["schedule"]
    assert second == first[1:] + first[:1]
    budget = report["budgets"][0]
    assert budget["max_namespace_bytes"] == budget["max_bytes"] // 2
    for case in budget["policies"].values():
        assert case["median_ms"] == median(sample["total_ms"] for sample in case["samples"])
        assert case["turns"][0]["kv_bytes"] <= budget["max_namespace_bytes"]
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and output.read_bytes() == raw
