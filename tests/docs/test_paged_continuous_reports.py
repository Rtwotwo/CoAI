"""Recompute each paired measurement from the committed per-request output."""

import json
from pathlib import Path
from statistics import median

from coai.harness import PREFILL_FAMILIES


DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_decode_page_report():
    rows = json.loads((DOCS / "benchmarks/paged-continuous-3060.json").read_bytes())
    guide = (DOCS / "paged_continuous.md").read_text(encoding="utf-8")
    assert sorted(r["family"] for r in rows) == sorted(PREFILL_FAMILIES)
    for row in rows:
        assert row["schema"] == "coai.paged_continuous.v1" and row["synthetic"]
        assert row["question_lengths"] == [97, 512, 1024]
        assert row["steps"] == 8 and row["repeats"] == 3 and row["page_size"] == 16
        assert "3060" in row["gpu"] and row["dtype"] == "torch.float32"
        unit = row["bytes_per_token"]
        page = row["page_size"]
        budget = row["limits"]["max_kv_bytes"]
        lengths = row["prompt_lengths"]
        reference = row["measurements"]["packed"]["samples"][0]["requests"]
        values, peaks = [], []
        for key in ("packed", "paged"):
            policy = row["measurements"][key]
            assert policy["decode_backend"] == ("packed" if key == "packed" else "paged_cuda")
            samples = policy["samples"]
            assert len(samples) == row["repeats"]
            elapsed = median(s["decode_ms"] for s in samples)
            assert elapsed == policy["median_decode_ms"] > 0
            assert elapsed / row["steps"] == policy["median_step_ms"]
            values.append(elapsed / row["steps"])
            peak = max(s["total_peak_bytes"] for s in samples)
            assert peak == policy["peak_total_bytes"]
            assert max(s["incremental_peak_bytes"] for s in samples) == policy["peak_incremental_bytes"]
            peaks.append(peak / 2**20)
            for sample in samples:
                assert sample["generated_tokens"] == 27 and sample["decode_tokens"] == 24
                assert sample["live_bytes"] + sample["incremental_peak_bytes"] == sample["total_peak_bytes"]
                assert sample["resident_bytes"] == 0
                assert sample["used_kv_bytes"] == sum(lengths) * unit
                if key == "packed":
                    cost = sum(n + row["steps"] for n in lengths) * unit
                    assert sample["pool_bytes"] == 0 and sample["allocated_kv_bytes"] == cost
                else:
                    cost = sum((n + row["steps"] + page - 1) // page for n in lengths) * page * unit
                    assert sample["pool_bytes"] == budget // (page * unit) * page * unit
                    assert sample["allocated_kv_bytes"] == sample["pool_bytes"]
                assert sample["active_kv_bytes"] == cost <= sample["allocated_kv_bytes"] <= budget
                for i, n in enumerate(lengths):
                    expected = reference[str(i)]
                    actual = sample["requests"][str(i)]
                    assert actual["tokens"] == expected["tokens"] and len(expected["tokens"]) == 9
                    assert actual["prompt_tokens"] == n
                    assert len(actual["logprobs"]) == len(expected["tokens"])
                    for a, b in zip(actual["logprobs"], expected["logprobs"], strict=True):
                        assert abs(a - b) <= row["max_logprob_error"][key] < 3e-5
        line = " | ".join(f"{n:.3f}" for n in values + peaks)
        assert f"| `{row['family']}` | {line} |" in guide
