"""Validate stage attribution and byte counts independently of measured times."""

import json
import sys

import pytest
import torch

from coai.harness import benchmark_image_snapshots
from coai.harness.bench import main


def test_snapshot_cli_tracks_cold_reordering_replacement_and_recovery(tmp_path, monkeypatch, capsys):
    output = tmp_path / "snapshot.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "image-snapshots", "--tokens", "7", "--tile-size", "24", "--patch-size", "4",
        "--warmup", "0", "--repeats", "2", "--output", str(output),
    ])
    before = torch.get_rng_state()
    threads = torch.get_num_threads()
    assert main() == 0
    assert torch.get_num_threads() == threads
    assert torch.equal(torch.get_rng_state(), before)
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(output.read_text("utf-8"))
    assert result["tile_size"] == 24 and result["tokens"] == 7
    profiles = result["profiles"]
    unit = 3 * 24 * 24 * 4
    assert profiles["prepared"]["registration"]["fingerprint_bytes"] == 5 * unit
    assert profiles["raw"]["registration"]["fingerprint_bytes"] == 0
    assert profiles["prepared"]["snapshots"]["tensor_bytes"] == 5 * unit
    assert profiles["prepared"]["snapshots"]["uses"] == 23
    assert profiles["raw"]["snapshots"]["uses"] == 0
    for mode, profile in profiles.items():
        assert [case["event"] for case in profile["events"]] == ["first", "reorder", "replace", "repeat", "rebuild"]
        assert profile["projections"]["misses"] == 6
        for step, expected, tiles in zip(profile["events"], [2, 0, 1, 0, 3], [6, 6, 8, 8, 8], strict=True):
            assert step["work"]["encoded_images"] == expected
            assert step["final_visible_tiles"][-1] == 0
            assert max(step["boundary_error"], step["decode_error"]) < 1e-5
            trace = step["profile"]
            assert trace["fingerprint_bytes"] == (tiles * unit if mode == "raw" else 0)
            calls = trace["calls"]
            assert calls["image_lookup"] == calls["image_routing"] == calls["image_kv_assembly"] == 1
            assert calls.get("vision", 0) == int(expected > 0)
            assert ("image_tiles" in calls) == ("fingerprint" in calls) == (mode == "raw")
            assert all(ms >= 0 for ms in trace["exclusive_ms"].values())
    for pairs in result["timings"].values():
        for timing in pairs.values():
            assert len(timing["milliseconds"]) == 2 and timing["median_ms"] > 0
            assert timing["incremental_peak_bytes"] is None
    with pytest.raises(SystemExit):
        main()
    assert result == json.loads(output.read_text("utf-8"))


@pytest.mark.parametrize("options", [
    {"tile_size": 15}, {"patch_size": 0}, {"tokens": 8182}, {"tile_size": 512, "patch_size": 4},
    {"warmup": -1}, {"repeats": False}, {"device": "meta"},
])
def test_invalid_snapshot_geometry(options):
    with pytest.raises(ValueError):
        benchmark_image_snapshots(**options)
