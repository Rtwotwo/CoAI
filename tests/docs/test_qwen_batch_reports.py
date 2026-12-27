"""Rebuild the Qwen video table and validate every edit and branch trace."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("stem,label,family,unit", (
    ("qwen2-5", "Qwen2.5-VL", "qwen2_5_vl", 512),
    ("qwen3", "Qwen3-VL", "qwen3_vl", 768),
))
def test_video_replay_capture(stem, label, family, unit):
    data = json.loads((DOCS / "benchmarks" / f"{stem}-batches-3060.json").read_bytes())
    guide = (DOCS / "qwen_batches.md").read_text(encoding="utf-8")
    assert data["schema"] == "coai.qwen_batches.v1" and data["synthetic"]
    assert data["family"] == family and "3060" in data["gpu"] and data["device"] == "cuda"
    assert data["torch"] == "2.5.1+cu121" and data["dtype"] == "torch.float32"
    assert (data["length"], data["seed"], data["repeats"], data["threads"]) == (1024, 711, 6, 1)
    assert data["bytes_per_token"] == unit and data["atol"] == data["rtol"] == 3e-5
    cases = data["measurements"]
    assert len(cases) == len(data["schedule"]) == 6
    for i, order in enumerate(data["schedule"]):
        assert order == list(cases)[i:] + list(cases)[:i]
    baselines = set()

    def check(errors):
        assert set(errors) == {"logits", "kv"}
        assert all(0 <= error < 3e-5 for error in errors.values())

    for result in cases.values():
        samples = result["samples"]
        assert len(samples) == 6
        assert median(s["ms"] for s in samples) == result["median_ms"]
        assert max(s["extra_peak_bytes"] for s in samples) == result["extra_peak_bytes"]
        for sample in samples:
            assert math.isfinite(sample["ms"]) and sample["ms"] > 0
            assert sample["extra_peak_bytes"] > 0 and sample["baseline_bytes"] > 0
            baselines.add(sample["baseline_bytes"])
            check(sample["errors"])
    assert len(baselines) == 1

    q3 = family == "qwen3_vl"
    assert set(data["variants"]) == {"original", "retime", "frame"}
    for key, audit in data["variants"].items():
        direct = cases["direct_" + key]
        reuse = cases["reuse_" + key]
        usage = audit["usage"]
        clock = key == "retime"
        lengths = [1074 + 2 * clock, 3, 135, 16] if q3 else [1065, 3, 135, 12]
        coords = [1055 + 2 * clock, 3, 133, 12] if q3 else [1054 - 8 * clock, 3, 133, 9]
        assert audit["lengths"] == lengths and audit["positions"] == coords
        assert usage["matched_tokens"][1:] == lengths[1:]
        computed = sum(lengths) - sum(usage["matched_tokens"])
        assert computed == usage["computed_tokens"]
        assert computed == {"original": 0, "retime": 23 if q3 else 22, "frame": 20 if q3 else 22}[key]
        assert usage["projected_misses"] == int(key == "frame")
        if clock:
            assert usage["projected_hits"] > 0
        if q3:
            assert usage["matched_video_groups"] == [3 if key == "original" else 1, 0, 0, 2]
        else:
            assert not usage["matched_video_groups"]
        check(audit["errors"])
        check(audit["projected_errors"])
        assert audit["kv_bytes"] == unit * sum(g["width"] * len(g["rows"]) for g in audit["groups"])
        assert audit["reserved_kv_bytes"] == audit["kv_bytes"] + 4 * unit * data["reserve_tokens"]
        trace = audit["trace"]
        assert trace["order"] == [1, 0, 0, 2]
        assert trace["parent_kv_bytes"] == audit["kv_bytes"] + 12 * unit
        for name, before in (("visible_after_pause", lengths), ("cursor_after_pause", coords)):
            assert trace[name] == [v + delta for v, delta in zip(before, (2, 0, 2, 2), strict=True)]
        assert trace["child_kv_bytes"] == unit * sum(trace["visible_after_pause"][i] for i in trace["order"])
        assert trace["cursor_after_resume"] == [trace["cursor_after_pause"][i] + 2 for i in trace["order"]]
        assert trace["overlap_kv_bytes"] == (
            data["prefix_kv_limit"] + trace["parent_kv_bytes"] + trace["child_kv_bytes"]
        )
        assert set(trace["errors"]) == {"decode", "fork", "source", "resume"}
        for errors in trace["errors"].values():
            check(errors)
        row = (f"| {label} | {key} | {computed} | {direct['median_ms']:.2f} | {reuse['median_ms']:.2f} | "
               f"{direct['extra_peak_bytes'] / 2**20:.2f} | {reuse['extra_peak_bytes'] / 2**20:.2f} |")
        assert row in guide
