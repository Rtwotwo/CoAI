"""Reconstruct the bounded replay tables and validate each captured forward."""

import json
from pathlib import Path
from statistics import median

import pytest


_DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("suffix,label", [("", "Dense"), ("-moe", "MoE")])
def test_issued_batch_and_traffic_evidence(suffix, label):
    path = _DOCS / "benchmarks" / f"hybrid-edits-qwen35{suffix}-3060.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    page = (_DOCS / "bounded_replay.md").read_text(encoding="utf-8")
    assert report["family"] == ("qwen3_5_moe" if suffix else "qwen3_5")
    assert report["schema"] == "coai.hybrid_pressure.v2" and report["synthetic"]
    assert report["length"] == 2048 and report["max_replay_tokens"] == 112
    assert report["edit_offsets"] == {"middle": 1024, "before": 2031, "after": 2032}
    assert report["max_bytes"] == 579584 and report["max_feature_bytes"] == 16384
    assert report["max_prefill_tokens"] == 256 and report["threads"] == 1
    assert report["seed"] == 711 and report["repeats"] == 4
    assert report["device"].startswith("cuda") and "3060" in report["gpu"]
    assert report["atol"] == report["rtol"] == 3e-5
    probe = report["copy_probe"]
    fixed = probe["bytes_per_copy"]
    assert len(probe["tensors"]) == 6
    assert sum(t["bytes"] for t in probe["tensors"]) == fixed == 7488
    for name, times in probe["samples_us"].items():
        assert len(times) == 7 and min(times) > 0 and probe["iterations"] == 32
        assert median(times) == probe["median_us"][name]
    assert f'| {label} | {probe["median_us"]["write"]:.2f} | {probe["median_us"]["restore"]:.2f} |' in page
    assert len(report["turns"]) == 14
    assert report["checkpoint_policies"] == ["terminal", "adaptive", "bounded", "budgeted"]
    keys = ["lru_" + p for p in report["checkpoint_policies"]]
    assert list(report["cases"]) == keys
    assert report["schedule"] == [keys[i:] + keys[:i] for i in range(len(keys))]
    for key, case in report["cases"].items():
        turns = case["turns"]
        before = 0
        for turn, source in zip(turns, report["turns"], strict=True):
            assert turn["computed"] == sum(source["lengths"]) - sum(turn["matched"])
            assert turn["computed"] == sum(turn["call_lengths"])
            assert turn["decoder_calls"] == len(turn["call_lengths"])
            assert max(turn["call_lengths"], default=0) <= 256
            assert 0 <= turn["replayed"] <= turn["computed"]
            assert turn["recurrent_bytes"] == fixed * turn["checkpoints"]
            writes = turn["checkpoints"] + turn["evictions"] - before
            reads = sum(length > 0 for length in turn["matched"])
            assert turn["written_recurrent_bytes"] == fixed * writes
            assert turn["restored_recurrent_bytes"] == fixed * reads
            assert turn["feature_bytes"] <= report["max_feature_bytes"]
            assert sum(turn[k] for k in ("attention_bytes", "hidden_bytes", "recurrent_bytes")) <= report["max_bytes"]
            assert set(turn["errors"]) == {"conv", "memory", "logits", "kv"}
            assert all(0 <= v < 1e-3 for v in turn["errors"].values())
            before = turn["checkpoints"]
        totals = case["summary"]
        for k in ("computed", "replayed", "decoder_calls", "relaxed_rows", "unretained_rows",
                  "written_recurrent_bytes", "restored_recurrent_bytes", "evictions", "vision_patches"):
            assert totals[k] == sum(row[k] for row in turns)
        assert max(t["replayed"] for t in turns) == totals["max_replayed"]
        if case["checkpoint"] == "bounded":
            assert totals["max_replayed"] <= report["max_replay_tokens"]
            assert totals["relaxed_rows"] == 0
        if case["checkpoint"] == "budgeted":
            assert totals["relaxed_rows"] > 0 and totals["unretained_rows"] == 0
            assert turns[1]["computed"] == 0
        assert set(case["branch"]["errors"]) == {"held", "pause", "fork", "resume", "parent"}
        assert len(case["samples"]) == 4
        for sample in case["samples"]:
            assert len(sample["turn_ms"]) == 14 and min(sample["turn_ms"]) > 0
            assert sample["total_ms"] == pytest.approx(sum(sample["turn_ms"]))
        assert case["median_ms"] == median(t["total_ms"] for t in case["samples"])
        table = (
            f'| {label} | {case["checkpoint"]} | {totals["computed"]:,} | {totals["replayed"]:,} | '
            f'{totals["max_replayed"]:,} | {totals["decoder_calls"]} | {totals["unretained_rows"]} | '
            f'{totals["written_recurrent_bytes"]:,} | {totals["restored_recurrent_bytes"]:,} | '
            f'{case["median_ms"]:,.2f} |'
        )
        assert table in page
