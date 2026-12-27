"""Rebuild the published LLaVA table from individual synchronized readings."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("name,label,expected,edited", (
    ("llava-batches-3060", "Images", [2611, 32, 1569, 849], 1298),
    ("llava-video-batches-3060", "Video", [1683, 32, 385, 849], 1426),
))
def test_llava_batch_trace(name, label, expected, edited):
    data = json.loads((DOCS / "benchmarks" / (name + ".json")).read_bytes())
    guide = (DOCS / "llava_batches.md").read_text(encoding="utf-8")
    assert data["schema"] == "coai.llava_batches.v1" and data["synthetic"]
    assert data["family"] == ("llava_next_video" if label == "Video" else "llava_next")
    assert data["device"] == "cuda" and "3060" in data["gpu"] and data["dtype"] == "torch.float32"
    assert data["lengths"] == expected and data["steps"] == 5
    assert data["seed"] == 314 and data["length"] == 512 and data["tile_size"] == 64
    assert data["bytes_per_token"] == 256 and data["query_chunk_size"] == 128
    assert data["max_kv_bytes"] == (max(expected) + 5) * 4 * 256
    assert data["padding_side"] == "right" and data["threads"] == 1
    assert data["repeats"] == len(data["schedule"]) == 6
    assert data["atol"] == data["rtol"] == 3e-5
    baselines = set()
    replay = data["prefix_replay"]
    errors = list(replay["errors"].values())
    assert replay["changed_hits"] == [edited, *expected[1:]]
    assert replay["restored_hits"] == expected
    work = replay["work"]
    if label == "Video":
        assert replay["edit"] == "frame"
        assert (work["projected_hits"], work["projected_misses"]) == (3, 1)
    else:
        assert replay["edit"] == "corner"
        assert (work["tile_hits"], work["tile_misses"]) == (3, 2)
    cases = data["measurements"]
    assert set(cases) == {f"{backend}_{policy}" for backend in ("sdpa", "tiled")
                          for policy in ("individual", "bucket", "padded")}
    for i, order in enumerate(data["schedule"]):
        assert order == list(cases)[i:] + list(cases)[:i]
    for mode, detail in cases.items():
        rows = []
        slots = 0
        backend, policy = mode.split("_")
        assert detail["text_query_chunk_size"] == (128 if backend == "tiled" else None)
        assert detail["max_batch_size"] == {"bucket": 2, "padded": 4, "individual": 1}[policy]
        assert detail["groups"] == cases["sdpa_" + policy]["groups"]
        for group in detail["groups"]:
            assert group["width"] == max(expected[r] for r in group["rows"])
            assert len(group["rows"]) == detail["max_batch_size"]
            rows.extend(group["rows"])
            slots += group["width"] * len(group["rows"])
        assert sorted(rows) == list(range(4)) and slots == detail["physical_slots"]
        assert detail["kv_bytes"] == slots * 256
        assert detail["reserved_kv_bytes"] == (slots + 20) * 256 <= data["max_kv_bytes"]
        assert set(detail["checks"]) == {"left", "right"}
        for check in detail["checks"].values():
            assert check["decoded_bytes"] == detail["reserved_kv_bytes"]
            assert check["compacted_bytes"] == (sum(expected) + 13) * 256
            assert check["resumed_bytes"] == check["compacted_bytes"] + 4 * 256
            assert set(check["errors"]) == {"prefill", "decode", "repack", "resume"}
            errors.extend(check["errors"].values())
        samples = detail["samples"]
        assert len(samples) == 6
        for sample in samples:
            assert math.isfinite(sample["ms"]) and sample["ms"] > 0
            assert sample["extra_peak_bytes"] >= detail["kv_bytes"]
            baselines.add(sample["baseline_bytes"])
            errors.append(sample["errors"])
        peak = max(s["extra_peak_bytes"] for s in samples)
        ms = median(s["ms"] for s in samples)
        assert detail["extra_peak_bytes"] == peak and detail["median_ms"] == ms
        assert f"| {label} | `{mode}` | {slots} | {peak / 2**20:.2f} | {ms:.2f} |" in guide
    assert len(baselines) == 1 and min(baselines) > 0
    for error in errors:
        assert set(error) == {"logits", "kv"}
        assert all(0 <= v <= data["atol"] for v in error.values())
