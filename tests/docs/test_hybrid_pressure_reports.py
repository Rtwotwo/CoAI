"""Recompute checkpoint work, branch charges and GPU trace medians from raw reports."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"
EVICTIONS = ["lru", "fifo", "lfu", "tlru"]
CHECKPOINTS = ["all", "media", "adaptive", "terminal"]


@pytest.mark.parametrize("file,family,label", [
    ("hybrid-pressure-qwen35-3060", "qwen3_5", "Dense"),
    ("hybrid-pressure-qwen35-moe-3060", "qwen3_5_moe", "MoE"),
])
def test_hybrid_video_measurements(file, family, label):
    data = json.loads((DOCS / "benchmarks" / (file + ".json")).read_bytes())
    guide = (DOCS / "hybrid_pressure.md").read_text(encoding="utf-8")
    assert data["schema"] == "coai.hybrid_pressure.v1" and data["synthetic"]
    assert data["family"] == family and "3060" in data["gpu"] and data["device"] == "cuda"
    assert data["torch"] == "2.5.1+cu121" and data["dtype"] == "torch.float32"
    assert data["atol"] == data["rtol"] == 3e-5
    assert data["threads"] == 1 and data["seed"] == 711 and data["length"] == 64
    assert data["max_bytes"] == 131072 and data["max_feature_bytes"] == 16384
    assert data["threshold_tokens"] == 32 and data["next_prompt_tokens"] == 8
    assert data["block_size"] == 16 and data["max_prefill_tokens"] == 64
    assert data["video_granularity"] == "group"
    assert data["geometry"] == dict(attention_layers=1, recurrent_layers=3, bytes_per_token=256,
                                    memory_bytes_per_row=4608, conv_bytes_per_row=2880)
    assert [(t["namespace"], t["variant"]) for t in data["turns"]] == [
        ("a", "original"), ("a", "original"), ("a", "frame"), ("b", "original"),
        ("a", "retime"), ("a", "original"), ("b", "frame"), ("a", "extend"),
    ]
    assert sum(sum(t["lengths"]) for t in data["turns"]) == 849
    assert len(data["cases"]) == 16 and len(data["schedule"]) == data["repeats"] == 4
    for i, order in enumerate(data["schedule"]):
        assert order == [f"{p}_{q}" for p in EVICTIONS[i:] + EVICTIONS[:i]
                         for q in CHECKPOINTS[i:] + CHECKPOINTS[:i]]
        assert set(order) == data["cases"].keys()

    def errors(values):
        assert values.keys() == {"conv", "memory", "kv", "logits"}
        assert all(0 <= error < 3e-5 for error in values.values())

    for name, case in data["cases"].items():
        assert name == f"{case['eviction']}_{case['checkpoint']}"
        turns, summary = case["turns"], case["summary"]
        charges = []
        seen = set()
        for event, turn in zip(data["turns"], turns, strict=True):
            errors(turn["errors"])
            if event["namespace"] not in seen:
                assert turn["matched"] == turn["matched_groups"] == [0, 0]
                assert turn["projected_hits"] == 0
                seen.add(event["namespace"])
            assert turn["computed"] == sum(event["lengths"]) - sum(turn["matched"])
            assert turn["computed"] == sum(turn["call_lengths"])
            assert turn["decoder_calls"] == len(turn["call_lengths"])
            assert all(0 < size <= data["max_prefill_tokens"] for size in turn["call_lengths"])
            assert 0 <= turn["replayed"] <= turn["computed"]
            assert turn["attention_bytes"] % 256 == 0
            assert turn["recurrent_bytes"] == 7488 * turn["checkpoints"]
            assert turn["hidden_bytes"] == 256 * turn["checkpoints"]
            charges.append(turn["recurrent_bytes"] + turn["attention_bytes"] + turn["hidden_bytes"])
            assert turn["feature_bytes"] <= data["max_feature_bytes"]
        for field in ("decoder_calls", "computed", "replayed", "promotions", "evictions",
                      "vision_patches", "projected_hits", "projected_misses"):
            assert summary[field] == sum(t[field] for t in turns)
        assert summary["peak_resident_bytes"] == max(charges) <= data["max_bytes"]
        assert summary["peak_recurrent_bytes"] == max(t["recurrent_bytes"] for t in turns)
        if case["checkpoint"] == "all":
            assert summary["replayed"] == 0
        branch = case["branch"]
        assert branch["visible"] == [3, 104, 104] and branch["positions"] == [3, 92, 92]
        assert branch["resumed_positions"] == [5, 94, 94]
        assert branch["child_attention_bytes"] == sum(branch["visible"]) * 256
        assert branch["child_recurrent_bytes"] == 3 * 7488
        assert branch["parent_bytes"] == 2 * (105 * 256 + 7488)
        assert branch["overlap_bytes"] == (branch["parent_bytes"] + data["max_bytes"]
                                            + branch["child_attention_bytes"] + branch["child_recurrent_bytes"])
        assert set(branch["errors"]) == {"held", "pause", "fork", "resume", "parent"}
        for values in branch["errors"].values():
            errors(values)
        assert len(case["samples"]) == 4
        totals = []
        for trial in case["samples"]:
            assert trial["max_extra_peak_bytes"] > 0 and len(trial["turn_ms"]) == 8
            assert all(ms > 0 and math.isfinite(ms) for ms in trial["turn_ms"])
            totals.append(sum(trial["turn_ms"]))
            assert math.isclose(totals[-1], trial["total_ms"], rel_tol=1e-12)
        assert math.isclose(case["median_ms"], median(totals), rel_tol=1e-12)
        row = (f"| {label} | {case['eviction']} | {case['checkpoint']} | {summary['computed']} | "
               f"{summary['replayed']} | {summary['decoder_calls']} | {summary['peak_recurrent_bytes']} | "
               f"{median(totals):.2f} |")
        assert guide.count(row) == 1
