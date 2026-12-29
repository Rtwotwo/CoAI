"""Reproducible numeric and CLI gates for mixed Aya Vision prefill."""

import json
import sys

import pytest
import torch

from coai.harness import benchmark_aya_suffix
from coai.harness.bench import main
from coai.harness.vlm import benchmark_aya_suffix as vlm_benchmark


@pytest.mark.parametrize("family", ["cohere", "cohere2"])
def test_measurements_and_reference(family):
    assert vlm_benchmark is benchmark_aya_suffix
    state = torch.random.get_rng_state()
    result = benchmark_aya_suffix(family=family, tokens=32, window=6, repeats=1, warmup=0)
    assert torch.equal(state, torch.random.get_rng_state())
    assert result["passed"] and result["family"] == family
    assert result["crop_counts"] == [1, 2, 1, 3, 1, 1, 2, 0]
    for mode, paths in result["scenarios"].items():
        serial, grouped = paths["serial"], paths["grouped"]
        assert grouped["suffix_tokens"] == serial["suffix_tokens"]
        assert grouped["live_kv_bytes"] == serial["live_kv_bytes"]
        assert grouped["persistent_tree_bytes"] == serial["persistent_tree_bytes"]
        assert grouped["projection_bytes"] == serial["projection_bytes"]
        if mode == "hot":
            assert grouped["forward_slots"] == 0 and not serial["decoder_calls"]
        else:
            assert len(grouped["decoder_calls"]) < len(serial["decoder_calls"])
        if mode == "cold":
            # At 32 text tokens the short rows run first. Three distinct
            # crops miss in that group. The longer rows add one new crop.
            assert grouped["vision_calls"] == [3, 1]
            assert grouped["usage"]["projected_misses"] == 4
            assert grouped["usage"]["projected_hits"] == 5
            assert grouped["usage"]["coalesced_images"] == 2
        for record in paths.values():
            assert record["same_winners"] and record["max_decode_error"] < 1e-5
            assert record["max_log_probability_error"] < 1e-5 and record["max_kv_error"] < 1e-5
            assert record["timing"]["incremental_peak_bytes"] is None
            assert record["timing"]["median_ms"] == record["timing"]["milliseconds"][0] > 0


def test_cli_and_no_overwrite(tmp_path, monkeypatch, capsys):
    target = tmp_path / "aya-suffix.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "aya-suffix", "--scenario", "mixed", "--tokens", "16", "--repeats", "1",
        "--max-prefix-kv-bytes", "512", "--warmup", "0", "--max-rows", "2", "--max-forward-tokens", "32", "--output", str(target),
    ])
    before = torch.get_num_threads()
    assert main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.loads(target.read_text()) == payload
    assert list(payload["scenarios"]) == ["mixed"]
    streamed = payload["scenarios"]["mixed"]["streamed"]
    assert 0 < streamed["prefix_workspace_bytes"] <= 512
    assert streamed["same_winners"] and streamed["timing"]["median_ms"] > 0
    for rows, width in payload["scenarios"]["mixed"]["grouped"]["decoder_calls"]:
        assert rows <= 2 and rows * width <= 32
    with pytest.raises(SystemExit):
        main()
    assert json.loads(target.read_text()) == payload
    assert before == torch.get_num_threads()


@pytest.mark.parametrize("kwargs", [
    {"family": "wrong"}, {"scenario": "unknown"}, {"tokens": 7}, {"tokens": 4097},
    {"max_prefix_kv_bytes": 0}, {"warmup": -1}, {"repeats": False}, {"max_rows": 0}, {"max_padding_fraction": -0.2},
])
def test_reject_bad_benchmark_inputs(kwargs):
    with pytest.raises(ValueError):
        benchmark_aya_suffix(**kwargs)
