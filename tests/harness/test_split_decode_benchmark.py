"""Ensure installed command contracts agree with callable benchmark output."""

import json
import sys

import pytest
import torch

from coai.harness import bench
from coai.harness.lm.long_context import benchmark_long_context
from coai.harness.kv.split_decode import benchmark_split_decode
from coai.training.__main__ import main as train


def test_split_decode_cli_two_storage_formats(monkeypatch, capsys, tmp_path):
    path = tmp_path / "decode.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "split-decode", "--lengths", "17", "39", "--steps", "3",
        "--page-size", "7", "--heads", "6", "--kv-heads", "2", "--width", "11",
        "--repeats", "1", "--warmup", "0", "--output", str(path),
    ])
    rng = torch.get_rng_state()
    assert bench.main() == 0
    assert torch.equal(torch.get_rng_state(), rng)
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "coai.split_decode.v1"
    assert [entry["layout"] for entry in report["measurements"]] == ["contiguous", "paged"] * 2
    for entry in report["measurements"]:
        assert entry["speedup"] is None and entry["workspace_bytes"] == 0
        assert entry["timings"]["torch"]["max_abs_error"] < 1e-5


def test_published_geometry_through_installed_training_dispatch(capsys):
    assert train(["verify-llama4", "--profile", "llama4-scout-17b-16e"]) == 0
    data = json.loads(capsys.readouterr().out)
    row, = data["profiles"]
    assert data["ok"] and row["parameters"] == 108_641_793_536
    assert row["metadata_source"] == "none" and row["device"] == "meta"


@pytest.mark.parametrize("options", [
    {"heads": 3, "kv_heads": 2}, {"width": 257}, {"lengths": []}, {"splits": 2}, {"steps": 517},
    {"page_size": 0}, {"warmup": -1}, {"device": "meta"}, {"dtype": "float16x"},
])
def test_reject_invalid_input_before_allocating(options):
    with pytest.raises(ValueError):
        benchmark_split_decode(**options)


@pytest.mark.parametrize("family", ["mistral", "mixtral", "qwen2", "glm4", "llama4_text"])
def test_additional_long_context_families(family):
    report = benchmark_long_context(family=family, chunk_size=7, lengths=[6, 7, 8, 15], warmup=0, repeats=1)
    assert report["passed"], report["results"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_report_covers_both_schedules_and_workspace():
    report = benchmark_split_decode(lengths=(127, 513), device="cuda", warmup=0, repeats=1)
    for entry in report["measurements"]:
        assert set(entry["timings"]) == {"single", "selected"}
        if entry["length"] == 127:
            assert entry["speedup"] is None
        else:
            assert entry["speedup"] > 0
            assert entry["workspace_bytes"] == 16 * 66 * 4 * entry["splits"]
