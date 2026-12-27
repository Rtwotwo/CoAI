"""Rebuild the published continuous-batching table and audit each request."""

import json
from pathlib import Path
from statistics import median

from coai.harness import PREFILL_FAMILIES


DOCS = Path(__file__).resolve().parents[2] / "docs"
LENGTHS = {"a": 7, "b": 2, "c": 5, "d": 4, "again": 4, "foreign": 3}


def test_trace_metrics_are_derived_from_raw_requests():
    records = json.loads((DOCS / "benchmarks/continuous-3060.json").read_text(encoding="utf-8"))
    guide = (DOCS / "continuous.md").read_text(encoding="utf-8")
    assert sorted(r["family"] for r in records) == sorted(PREFILL_FAMILIES)
    for record in records:
        assert record["schema"] == "coai.continuous.v1" and record["synthetic"]
        assert record["repeats"] == 3 and "3060" in record["gpu"]
        assert record["delivered_tokens"] == sum(LENGTHS.values())
        assert max(record["max_logprob_error"].values()) < 5e-7
        reference = None
        cells = []
        for policy in ("isolated", "continuous", "resident"):
            isolated = policy == "isolated"
            limits = record["limits"][policy]
            trace = record["warmup_steps"][policy]
            for i, step in enumerate(trace):
                state, work = step["state"], step["execution"]
                assert state["steps"] == i + 1
                assert state["active"] <= limits["max_active"]
                assert state["used_kv_bytes"] <= state["active_kv_bytes"]
                assert state["active_kv_bytes"] + limits["resident_bytes"] <= limits["max_kv_bytes"]
                assert state["resident_bytes"] <= limits["resident_bytes"]
                assert work["prefill_tokens"] <= limits["max_prefill_tokens"]
                if not isolated and i >= 2:
                    assert state["cancelled"] == 2
                    assert not set(work["prefill_group"]).intersection({"b", "waiting"})
                    assert all("b" not in group for group in work["decode_groups"])
            if not isolated:
                assert trace[2]["execution"]["prefill_group"] == ["d"]
            final = trace[-1]["state"]
            assert final["completed"] == (6 if isolated else 5)
            assert final["active_kv_bytes"] == final["waiting_bytes"] == 0
            assert final["active"] == final["waiting"] == 0
            summary = record["measurements"][policy]
            samples = summary["samples"]
            assert len(samples) == 3
            assert summary["peak_incremental_bytes"] == max(s["incremental_peak_bytes"] for s in samples)
            first, gaps = [], []
            for sample in samples:
                assert sample["decode_calls"] == (19 if isolated else 10)
                assert sample["step_count"] == len(trace)
                assert (sample["cancelled_kv_bytes"] > 0) == (not isolated)
                rows = sample["requests"]
                tokens = {key: row["tokens"] for key, row in rows.items()}
                assert {key: len(ids) for key, ids in tokens.items()} == LENGTHS
                if reference is None:
                    reference = tokens
                assert tokens == reference
                assert rows["foreign"]["matched_tokens"] == 0
                repeated = rows["again"]
                assert repeated["matched_tokens"] == (repeated["prompt_tokens"] if policy == "resident" else 0)
                for key, row in rows.items():
                    assert len(row["gaps_ms"]) == LENGTHS[key] - 1
                    assert len(row["logprobs"]) == LENGTHS[key]
                    assert row["first_ms"] + sum(row["gaps_ms"]) <= sample["elapsed_ms"]
                    first.append(row["first_ms"])
                    gaps.extend(row["gaps_ms"])
            assert len(first) == 18 and len(gaps) == 57
            stats = median(s["elapsed_ms"] for s in samples), median(first), median(gaps)
            assert stats == (summary["median_elapsed_ms"], summary["median_first_ms"], summary["median_gap_ms"])
            assert summary["worst_gap_ms"] == max(gaps)
            cells.append(" / ".join(f"{x:.2f}" for x in stats))
        assert f"| `{record['family']}` | " + " | ".join(cells) + " |" in guide
