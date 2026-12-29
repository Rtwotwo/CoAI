"""Verify numerical gates and recompute the published Aya suffix measurements."""

import json
from pathlib import Path
import statistics

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("key", ["128", "1024", "staged-128"])
def test_report_is_consistent_with_tables(key):
    filename = f"aya-suffix-{key}-3060.json"
    data = json.loads((ROOT / "docs" / "benchmarks" / filename).read_text(encoding="utf-8"))
    guide = (ROOT / "docs" / "aya_suffix.md").read_text(encoding="utf-8")
    assert f"(benchmarks/{filename})" in guide
    assert data["family"] == "cohere2" and data["synthetic"] and data["passed"]
    assert data["seed"] == 71 and data["precision"] == "float32"
    assert data.get("media_staging_bytes", 0) == (65536 if key.startswith("staged") else 0)
    assert data["crop_counts"] == [1, 2, 1, 3, 1, 1, 2, 0]
    assert set(data["scenarios"]) == {"cold", "mixed", "hot"}
    assert data["tokens"] == int(key.split("-")[-1])
    for mode, paths in data["scenarios"].items():
        metrics = []
        for name in ("serial", "grouped"):
            record = paths[name]
            usage = record["usage"]
            assert record["same_winners"]
            for metric in ("max_kv_error", "max_logits_error", "max_decode_error", "max_log_probability_error"):
                assert 0 <= record[metric] < 1e-5
            assert record["forward_slots"] == sum(n * w for n, w in record["decoder_calls"])
            active = sum(usage["valid_tokens"]) - sum(usage["matched_tokens"])
            assert record["suffix_tokens"] == active
            assert record["padding_slots"] == record["forward_slots"] - active
            assert sum(record["vision_calls"]) == usage["projected_misses"]
            assert record["live_kv_bytes"] == 8 * (3 * 31 + max(usage["valid_tokens"])) * 2 * 2 * 8 * 4
            assert len(record["decoder_calls"]) == {
                "cold": (8, 2), "mixed": (6, 2), "hot": (0, 0),
            }[mode][name == "grouped"]
            timing = record["timing"]
            samples = timing["milliseconds"]
            assert len(samples) == data["repeats"] == 7
            assert min(samples) > 0 and statistics.median(samples) == timing["median_ms"]
            metrics += [f'{timing["median_ms"]:.2f}', f'{timing["incremental_peak_bytes"] / (1 << 20):.2f}']
        for field in ("persistent_tree_bytes", "live_kv_bytes", "projection_bytes", "suffix_tokens"):
            assert paths["serial"][field] == paths["grouped"][field]
        assert "| " + " | ".join([key, mode, *metrics]) + " |" in guide


def test_three_way_replay_and_prefix_workspace():
    name = "aya-streamed-3060.json"
    data = json.loads((ROOT / "docs" / "benchmarks" / name).read_text(encoding="utf-8"))
    guide = (ROOT / "docs" / "aya_suffix.md").read_text(encoding="utf-8")
    assert f"(benchmarks/{name})" in guide
    assert data["passed"] and data["synthetic"] and data["tokens"] == 1024
    assert data["media_staging_bytes"] == 65536
    assert data["options"]["max_prefix_kv_bytes"] == 32768
    paths = data["scenarios"]["mixed"]
    assert set(paths) == {"serial", "grouped", "streamed"}
    assert paths["streamed"]["prefix_tile_columns"] == [85, 85]
    assert paths["streamed"]["prefix_workspace_bytes"] == 85 * 3 * 2 * 2 * 8 * 4
    for key, record in paths.items():
        assert record["same_winners"]
        assert record["usage"]["matched_tokens"] == paths["serial"]["usage"]["matched_tokens"]
        assert record["live_kv_bytes"] == paths["serial"]["live_kv_bytes"]
        assert all(0 <= v < 1e-5 for k, v in record.items() if k.startswith("max_"))
        timing = record["timing"]
        assert len(timing["milliseconds"]) == data["repeats"] == 6
        ms = statistics.median(timing["milliseconds"])
        assert ms == timing["median_ms"]
        mib = timing["incremental_peak_bytes"] / (1 << 20)
        tile = record["prefix_workspace_bytes"] or "n/a"
        assert f"| {key} | {ms:.2f} | {mib:.2f} | {tile} |" in guide
