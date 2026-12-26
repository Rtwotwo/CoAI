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


@pytest.mark.parametrize("history", ["31", "255", "1023", "1023-tight"])
def test_paged_decode_recordings(history):
    """Keep the reported byte counts tied to the actual replay geometry."""
    def read(label):
        path = ROOT / f"qwen2_5_vl-pages-{label}-3060.json"
        return json.loads(path.read_text(encoding="utf-8"))

    data = read(history)
    assert data["family"] == "qwen2_5_vl" and data["decode_backend"] == "cuda"
    assert data["synthetic"] and data["text_length"] == 4096
    assert data["history"] == int(history.split("-")[0])
    assert data["parents"][0][:2] == [0, 0]
    assert data["active_rows"] == [8, 8, 6, 6, 3, 3, 2, 2]
    assert sum(data["active_rows"]) == data["tokens"] == 38
    assert max(data["max_abs_error"].values()) == 0
    kv = data["kv_bytes"]
    assert kv["written"] == [512 * n for n in data["active_rows"]]
    assert sum(kv["written"]) == kv["total_written"] == 19456
    assert kv["copied"]["paged"] == [15 * 512] + [0] * 7
    for name, samples in data["timings"].items():
        assert samples["median_ms"] == median(samples["milliseconds"])
        assert len(samples["milliseconds"]) == data["repeats"] == 6
        assert sum(order[0] == name for order in data["trial_order"]) == 3
        assert samples["incremental_peak_bytes"] > 0
        assert sum(kv["copied"][name]) == kv["total_copied"][name]
    assert sum(kv["private"]) - kv["total_written"] == kv["total_copied"]["compact"]
    assert data["pages"]["reserved_bytes"] == 512 * data["page_size"] * data["max_pages"]
    if history.endswith("tight"):
        original = read("1023")
        for key in ("history_lengths", "parents", "lengths", "seed", "kv_bytes", "prompt_width"):
            assert original[key] == data[key]
        assert data["max_pages"] == 326
        assert data["pages"]["batch_pages"] == original["pages"]["batch_pages"]
