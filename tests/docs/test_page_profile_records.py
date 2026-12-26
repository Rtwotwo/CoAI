"""Check the published incremental page-table replays against their controls."""

import json
from pathlib import Path
from statistics import median

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


@pytest.mark.parametrize("family,history,layers", [
    ("qwen2_5_vl", 31, 2), ("qwen2_5_vl", 255, 2), ("qwen2_5_vl", 1023, 2),
    ("paligemma2", 255, 3), ("loopvl", 255, 16),
])
def test_metadata_profile_records(family, history, layers):
    path = ROOT / f"{family}-page-profile-{history}-3060.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["family"], data["history"], data["layers"]) == (family, history, layers)
    assert data["device"] == data["decode_backend"] == "cuda" and data["synthetic"]
    assert data["max_abs_error"] == {"logits": 0., "kv": 0.}
    assert data["active_rows"] == [8, 8, 6, 6, 3, 3, 2, 2] and data["tokens"] == 38
    assert data["parents"][0][0:2] == [0, 0]
    assert len(data["trial_order"]) == data["repeats"] == 6
    assert data["kv_bytes"]["copied"]["incremental"] == data["kv_bytes"]["copied"]["rebuild"]
    assert data["pages"]["live_pages"] == data["pages"]["batch_pages"]
    assert data["table_bytes"]["rebuild"] == dict(fork=0, advances=[0] * 8)
    for mode, profile in data["profiles"].items():
        assert sum(row[0] == mode for row in data["trial_order"]) == 3
        phases = profile["phases"]
        assert set(phases) == {"encode", "transfer", "select", "patch", "attention", "append"}
        for sample in (data["timings"][mode], *phases.values()):
            assert len(sample["milliseconds"]) == data["repeats"]
            assert sample["median_ms"] == median(sample["milliseconds"])

    baseline = data["profiles"]["rebuild"]
    update = data["profiles"]["incremental"]
    assert baseline["transfers"] == layers * 8 and update["transfers"] == 11
    assert baseline["reused_ids"] == 0
    if history == 31:
        assert update["reused_ids"] == 0
        assert update["encoded_bytes"] > baseline["encoded_bytes"]
    else:
        assert update["reused_ids"] > 0 and update["encoded_ids"] == 9 * layers
        assert update["encoded_bytes"] < baseline["encoded_bytes"]
    if family == "qwen2_5_vl":
        suffix = "-tight" if history == 1023 else ""
        old = ROOT / f"qwen2_5_vl-pages-{history}{suffix}-3060.json"
        original = json.loads(old.read_text(encoding="utf-8"))
        for name in ("history_lengths", "parents", "lengths", "max_pages", "seed", "prompt_width",
                     "tile_size", "page_size", "next_position", "pages"):
            assert data[name] == original[name]
        assert data["kv_bytes"]["private"] == original["kv_bytes"]["private"]
