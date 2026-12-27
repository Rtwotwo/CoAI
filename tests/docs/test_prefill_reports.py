"""Recompute prefill statistics from raw per-group and per-request traces."""

import json
from pathlib import Path
from statistics import median

from coai.harness import PREFILL_FAMILIES


ROOT = Path(__file__).resolve().parents[2] / "docs"


def _verify(record):
    assert record["schema"] == "coai.prefill.v1" and record["synthetic"]
    assert record["gpu"] and record["repeats"] == 3
    limits = record["limits"]
    batch = len(record["question_lengths"])
    answers = None
    for key, policy in record["measurements"].items():
        assert max(record["audit_max_abs"][key].values()) < 3e-5
        for stage, measurement in policy.items():
            samples = measurement["samples"]
            assert len(samples) == record["repeats"]
            assert median(s["elapsed_ms"] for s in samples) == measurement["median_elapsed_ms"]
            rows = [r for s in samples for r in s["requests"]]
            assert median(r["ready_ms"] for r in rows) == measurement["median_ready_ms"]
            peak = max(g["incremental_peak_bytes"] for s in samples for g in s["groups"])
            assert peak == measurement["peak_incremental_bytes"]
            for sample in samples:
                if answers is None:
                    answers = sample["first_tokens"]
                assert sample["first_tokens"] == answers
                assert sorted(i for g in sample["groups"] for i in g["rows"]) == list(range(batch))
                for ordinal, group in enumerate(sample["groups"]):
                    selected = [sample["requests"][i] for i in group["rows"]]
                    assert all(r["group"] == ordinal and r["group_peak_bytes"] == group["peak_allocated_bytes"]
                               for r in selected)
                    assert all(0 <= r["bypasses"] <= limits["max_bypass"] for r in selected)
                    assert group["wait_ms"] <= group["ready_ms"] <= sample["elapsed_ms"]
                    assert sum(r["length"] for r in selected) == group["valid_tokens"]
                    assert len(selected) * max(r["length"] for r in selected) == group["padded_tokens"]
                    assert group["issued_kv_bytes"] == group["padded_tokens"] * record["bytes_per_token"]
                    assert group["resident_bytes"] <= record["resident_bytes"]
                    assert group["issued_kv_bytes"] + record["resident_bytes"] <= limits["max_kv_bytes"]
                    if stage == "replay":
                        assert all(r["length"] == r["matched"] for r in selected)


def test_prefill_reports_and_published_timings():
    guide = (ROOT / "prefill.md").read_text(encoding="utf-8")
    reports = json.loads((ROOT / "benchmarks/prefill-3060.json").read_bytes())
    assert sorted(r["family"] for r in reports) == sorted(PREFILL_FAMILIES)
    for record in reports:
        _verify(record)
        numbers = [record["measurements"][policy][stage]["median_elapsed_ms"]
                   for stage in ("cold", "replay") for policy in ("fifo_serial", "planned_batch")]
        assert "| " + record["family"] + " | " + " | ".join(f"{ms:.2f}" for ms in numbers) + " |" in guide
    bounded = json.loads((ROOT / "benchmarks/prefill-bounded-3060.json").read_bytes())
    _verify(bounded)
    assert bounded["max_forward_tokens"] == 160
    for sample in bounded["measurements"]["planned_batch"]["cold"]["samples"]:
        assert [(g["strategy"], g["padded_tokens"]) for g in sample["groups"]] == [
            ("cold_batch", 116), ("bounded_batch", 444),
        ]
