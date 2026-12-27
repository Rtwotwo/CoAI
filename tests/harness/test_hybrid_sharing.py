"""Verify the paired hybrid sharing experiment from independently counted work."""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_hybrid_sharing, hybrid_sharing


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_equal_work_saves_physical_bytes_and_pressure_avoids_replay(family):
    state = torch.get_rng_state()
    report = benchmark_hybrid_sharing(family=family, length=64, answers=4, repeats=1)
    assert torch.equal(torch.get_rng_state(), state)
    cases = report["cases"]
    assert len(report["turns"]) == 12
    assert report["schedule"] == [list(cases)]
    plain = cases["roomy_terminal_private"]["summary"]
    shared = cases["roomy_terminal_shared"]["summary"]
    assert plain["computed"] == shared["computed"]
    assert plain["wave_shared_bytes"] == 0
    assert shared["wave_shared_bytes"] > 0 and shared["compared_pages"] > 0
    assert plain["wave_bytes"] == shared["wave_bytes"] + shared["wave_shared_bytes"]
    assert plain["wave_attention_bytes"] == shared["wave_attention_bytes"] + shared["wave_shared_bytes"]
    assert plain["repeat_hits"] == shared["repeat_hits"] == 4
    assert cases["tight_terminal_private"]["summary"]["repeat_hits"] < 4
    assert cases["tight_terminal_shared"]["summary"]["repeat_hits"] == 4
    for key, case in cases.items():
        size, placement, layout = key.split("_")
        assert case["checkpoint"] == placement
        summary = case["summary"]
        assert summary["peak_resident_bytes"] <= report["limits"][size]
        assert summary["mismatched_pages"] <= summary["compared_pages"]
        for turn in case["turns"]:
            assert turn["resident_bytes"] + turn["shared_attention_bytes"] == turn["logical_bytes"]
            assert turn["computed"] == sum(turn["call_lengths"])
            if layout == "private":
                assert turn["page_references"] == turn["attention_pages"] == 0
            else:
                assert turn["page_references"] >= turn["attention_pages"] > 0
        assert set(case["branch"]["errors"]) == {"held", "pause", "fork", "resume", "parent"}


def test_zero_storage_and_cli_reverses_trials_without_overwriting(tmp_path, capsys, monkeypatch):
    path = tmp_path / "branches.json"
    threads = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "hybrid-sharing", "--length", "16", "--answers", "2",
        "--repeats", "2", "--tight-bytes", "1", "--output", str(path),
    ])
    assert bench.main() == 0
    saved = path.read_bytes()
    report = json.loads(saved)
    assert report == json.loads(capsys.readouterr().out)
    first, second = report["schedule"]
    assert first == second[::-1]
    for name, case in report["cases"].items():
        assert case["median_ms"] == median(t["total_ms"] for t in case["samples"])
        if name.startswith("tight"):
            assert case["summary"]["peak_resident_bytes"] == 0
            assert case["summary"]["repeat_hits"] == 0
    with pytest.raises(SystemExit):
        bench.main()
    assert path.read_bytes() == saved and threads == torch.get_num_threads()


def test_hidden_storage_disagreement_prevents_reporting(monkeypatch):
    original = hybrid_sharing._allocated
    def underestimate(store):
        logical, physical = original(store)
        return logical, physical - 1
    monkeypatch.setattr(hybrid_sharing, "_allocated", underestimate)
    with pytest.raises(AssertionError, match="independently counted"):
        benchmark_hybrid_sharing(length=16, repeats=1, answers=2)


@pytest.mark.parametrize("kw", [
    {"family": "unknown"}, {"device": "meta"}, {"length": 0}, {"answers": 33},
    {"answers": True}, {"answers": 1}, {"tight_bytes": 0}, {"tight_bytes": True},
    {"max_feature_bytes": -1}, {"max_prefill_tokens": 1}, {"repeats": 0},
])
def test_invalid_controls_are_rejected(kw):
    with pytest.raises(ValueError):
        benchmark_hybrid_sharing(**kw)
