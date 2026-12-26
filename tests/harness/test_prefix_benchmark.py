"""Gate the public benchmark on family-specific reuse and numerical parity."""

import json
import sys

import pytest

from coai.harness.bench import main


@pytest.mark.parametrize("family", ["qwen3_vl", "paligemma", "paligemma2"])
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
    assert check["different_question"]["computed_tokens"] == (2 if family == "qwen3_vl" else report["prefix_slots"])
    for result in check.values():
        assert max(result[k] for k in ("max_kv_error", "max_prefill_error", "max_decode_error")) < 1e-5
    assert ("features_only" in report["timings"]) == (family != "qwen3_vl")
    assert all(x["median_ms"] > 0 for x in report["timings"].values())
