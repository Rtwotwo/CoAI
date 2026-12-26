"""Gate the public benchmark on family-specific reuse and numerical parity."""

import json
import sys

import pytest

from coai.harness.bench import main


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl", "paligemma", "paligemma2", "gemma3", "loopvl"])
def test_prefix_cli(family, monkeypatch, tmp_path):
    path = tmp_path / "reuse.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "prefix", "--family", family, "--image-size", "16", "--text-length", "8",
        "--block-size", "4", "--warmup", "0", "--repeats", "1", "--output", str(path),
    ])
    assert main() == 0
    report = json.loads(path.read_text())
    check = report["checks"]
    assert check["identical"]["computed_tokens"] == 0
    assert check["different_image"]["usage"]["matched_images"] == [0]
    if family == "gemma3":
        assert 0 < check["different_question"]["computed_tokens"] <= 4
        assert report["layer_slots"] == [15, 15, report["prefix_slots"]]
        assert report["issued_kv_bytes"] < report["full_kv_bytes"]
    else:
        expected = 2 if family in ("qwen2_5_vl", "qwen3_vl") else report["prefix_slots"]
        assert check["different_question"]["computed_tokens"] == expected
        assert report["issued_kv_bytes"] == report["full_kv_bytes"]
    if family in ("gemma3", "loopvl", "qwen2_5_vl", "qwen3_vl"):
        assert check["different_header"]["usage"]["projected_hits"] == 1
        assert check["different_header"]["usage"]["matched_images"] == [0]
        assert check["different_image"]["usage"]["projected_misses"] == 1
        assert check["different_question"]["usage"]["projected_hits"] == int(family == "loopvl")
        assert report["image_feature_bytes"] > 0
        assert "new_header" in report["timings"]
    for result in check.values():
        assert max(result[k] for k in ("max_kv_error", "max_prefill_error", "max_decode_error")) < 1e-5
    assert ("features_only" in report["timings"]) == family.startswith("paligemma")
    assert all(x["median_ms"] > 0 for x in report["timings"].values())
