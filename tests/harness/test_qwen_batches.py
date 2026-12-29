"""Account for physical keys, multimodal time and replay work independently."""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_qwen_batches
from coai.harness.vlm.qwen_batches import _fixture
from coai.inference import QwenVLBatcher


@pytest.mark.parametrize("family", ("qwen2_5_vl", "qwen3_vl"))
def test_timed_edits_and_resumed_candidates(family):
    rng = torch.get_rng_state()
    report = benchmark_qwen_batches(family=family, length=16, seed=15, repeats=2)
    assert torch.equal(rng, torch.get_rng_state())
    assert report["family"] == family and report["synthetic"]
    assert report["gpu"] is None
    assert len(report["measurements"]) == 6
    a, b = report["schedule"]
    assert b == a[1:] + a[:1]
    original, retime, frame = (report["variants"][k] for k in ("original", "retime", "frame"))
    assert original["positions"] == frame["positions"]
    assert original["lengths"] == frame["lengths"]
    assert original["lengths"][0] != original["positions"][0]
    assert original["usage"]["computed_tokens"] == 0
    assert retime["usage"]["projected_hits"] > 0
    assert retime["usage"]["projected_misses"] == 0
    assert frame["usage"]["projected_misses"] == 1
    assert retime["positions"][1:] == original["positions"][1:]
    assert retime["lengths"][1:] == original["lengths"][1:]
    if family == "qwen3_vl":
        assert retime["lengths"][0] == original["lengths"][0] + 2
        assert retime["positions"][0] == original["positions"][0] + 2
        assert retime["usage"]["matched_video_groups"] == (1, 0, 0, 2)
    else:
        assert retime["lengths"] == original["lengths"]
        assert retime["positions"][0] == original["positions"][0] - 8
        assert retime["usage"]["matched_video_groups"] == ()
    for case in report["variants"].values():
        trace = case["trace"]
        assert case["kv_bytes"] < case["reserved_kv_bytes"] <= report["active_kv_bytes"]
        assert trace["order"] == (1, 0, 0, 2)
        for field, after in (("lengths", "visible_after_pause"), ("positions", "cursor_after_pause")):
            assert trace[after] == [n + delta for n, delta in zip(case[field], (2, 0, 2, 2), strict=True)]
        assert trace["cursor_after_resume"] == [trace["cursor_after_pause"][i] + 2 for i in trace["order"]]
        assert set(trace["errors"]) == {"decode", "fork", "resume", "source"}
        assert trace["overlap_kv_bytes"] == (
            trace["parent_kv_bytes"] + trace["child_kv_bytes"] + report["prefix_kv_limit"]
        )
    for result in report["measurements"].values():
        assert result["median_ms"] == median(s["ms"] for s in result["samples"])
        assert result["extra_peak_bytes"] is None
        for sample in result["samples"]:
            assert sample["baseline_bytes"] is None and sample["ms"] > 0
            assert sample["extra_peak_bytes"] is None
            assert max(sample["errors"].values()) < 3e-5
    json.dumps(report, allow_nan=False)


def test_cold_prefill_does_not_share_long_text_in_the_same_batch():
    # The shorter text spans an entire cache block at this size.
    _, _, _, requests = _fixture("qwen2_5_vl", 1024, 711, torch.device("cpu"))
    for rows in requests.values():
        assert len(rows[2][0]) == 128
        assert len({row[0][0] for row in rows}) == 4


def test_corrupt_fork_cursor_is_caught_before_resume(monkeypatch):
    original = QwenVLBatcher.repack

    def corrupt(self, *args, **kwargs):
        child = original(self, *args, **kwargs)
        child.caches[-1].next_position[-1] += 1
        return child

    monkeypatch.setattr(QwenVLBatcher, "repack", corrupt)
    with pytest.raises(AssertionError):
        benchmark_qwen_batches(length=8, repeats=1)


@pytest.mark.parametrize("options", [
    {"family": "llava"}, {"device": "meta"}, {"device": "invalid"},
    {"seed": False}, {"seed": 1 << 64}, {"length": 0}, {"repeats": True},
])
def test_reject_invalid_workload(options):
    with pytest.raises(ValueError):
        benchmark_qwen_batches(**options)


def test_command_preserves_output_and_restores_threads(tmp_path, monkeypatch, capsys):
    path = tmp_path / "replay.json"
    previous = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "qwen-batches", "--family", "qwen3_vl", "--length", "8",
        "--repeats", "1", "--output", str(path),
    ])
    assert bench.main() == 0
    content = path.read_text(encoding="utf-8")
    assert json.loads(capsys.readouterr().out) == json.loads(content)
    assert torch.get_num_threads() == previous
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and path.read_text(encoding="utf-8") == content
