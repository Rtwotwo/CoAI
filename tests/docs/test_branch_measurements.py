"""Keep the long-context GPU evidence reproducible across releases."""

import json
from pathlib import Path
from statistics import median

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


@pytest.mark.parametrize("length", [256, 4096, 16384])
def test_shared_decode_recordings(length):
    """The paired replays must exercise the same active tokens and KV sizes."""
    def read(label):
        path = ROOT / f"qwen2_5_vl-{label}-{length}-3060.json"
        return json.loads(path.read_text(encoding="utf-8"))

    report = read("interleaved")
    assert report["decode_backend"] == "compare"
    assert report["text_length"] == length
    assert report["synthetic"] and report["device"] == "cuda"
    assert report["active_rows"] == [8, 8, 6, 6, 4, 4, 2, 2]
    assert report["tokens"] == sum(report["active_rows"])
    assert report["kv_bytes"]["shared"] == [
        report["kv_bytes"]["prompt"] + value for value in report["kv_bytes"]["private"]
    ]
    for label, backend in (("decode", "tiled"), ("cuda-decode", "cuda")):
        paired = read(label)
        for field in ("family", "seed", "dtype", "accelerator", "requests", "tile_size", "prompt_width",
                      "next_position", "lengths", "active_rows", "kv_bytes"):
            assert paired[field] == report[field]
        assert max(paired["max_abs_error"].values()) < 3e-5
        assert max(report["max_abs_error"][backend].values()) < 3e-5

    for mode in ("replicated", "tiled", "cuda"):
        positions = [order.index(mode) for order in report["trial_order"]]
        assert sorted(positions) == [0, 0, 1, 1, 2, 2]
        timing = report["timings"][mode]
        assert len(timing["milliseconds"]) == report["repeats"]
        assert median(timing["milliseconds"]) == timing["median_ms"]
        assert timing["incremental_peak_bytes"] > 0
