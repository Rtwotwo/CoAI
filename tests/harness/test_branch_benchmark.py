"""Validate the CLI payload, including the distinction between KV and peak memory."""

import json
import sys

import pytest

from coai.harness import bench
from coai.harness.kv.branch_benchmark import benchmark_branches


@pytest.mark.parametrize("family", (
    "loopvl", "gemma3", "qwen2_5_vl", "qwen3_vl", "idefics3", "paligemma", "paligemma2",
))
def test_paired_trials(family, monkeypatch, tmp_path, capsys):
    output = tmp_path / "branches.json"
    args = ["coai-bench", "branches", "--family", family, "--requests", "4", "--width", "5",
            "--text-length", "12", "--warmup", "0", "--repeats", "1", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    assert bench.main() == 0
    report = json.loads(output.read_text(encoding="utf8"))
    assert json.loads(capsys.readouterr().out) == report
    assert report["family"] == family and report["synthetic"]
    assert len(report["groups"]) == 1
    assert report["groups"][0]["rows"] == [0, 1, 2, 3]
    assert report["kv_bytes"]["grouped"] < report["kv_bytes"]["issued"]
    assert max(report["max_abs_error"].values()) < 3e-5
    assert len(report["timings"]) == 5
    for entry in report["timings"].values():
        assert entry["incremental_peak_bytes"] is None
        assert entry["median_ms"] == entry["milliseconds"][0]
    with pytest.raises(FileExistsError):
        bench.main()


def test_invalid_geometry():
    for options in (dict(family="unknown"), dict(warmup=-1), dict(requests=0), dict(width=10, max_tokens=9)):
        with pytest.raises(ValueError):
            benchmark_branches(**options)
