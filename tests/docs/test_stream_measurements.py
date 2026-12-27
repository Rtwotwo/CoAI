"""Verify published measurements against their raw samples and dispatch rules."""

import json
from pathlib import Path
from statistics import median

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


@pytest.mark.parametrize("name", ["1stream", "2streams", "sweep"])
def test_expert_decode_samples(name):
    data = json.loads((ROOT / f"expert-3060-{name}.json").read_text(encoding="utf-8"))
    assert data["scope"] == "Llama4TextMoe.forward" and data["shared_expert"]
    assert data["memory"]["estimated_peak_bytes"] <= data["memory"]["limit_bytes"]
    limit = data.get("expert_max_rows", 8)
    assert limit == (256 if name == "sweep" else 8)
    for row in data["measurements"]:
        assert row["total_tokens"] == row["tokens"] * data["streams"]
        assert len(row["expert_counts"]) == data["streams"]
        assert all(sum(counts) == row["tokens"] for counts in row["expert_counts"])
        assert row["max_logit_error"] == 0 and row["max_abs_error"] < 0.003
        eager, candidate = (row["timings"][mode] for mode in ("eager", "cuda"))
        for timing in (eager, candidate):
            assert len(timing["milliseconds"]) == data["repeats"]
            assert median(timing["milliseconds"]) == timing["median_ms"] > 0
        if row["tokens"] > limit:
            assert candidate["effective_backend"] == "eager"
            assert row["speedup"] is None and row["fallback_reason"] == f"tokens_gt_{limit}"
        else:
            assert candidate["effective_backend"] == "cuda"
            assert row["speedup"] == pytest.approx(eager["median_ms"] / candidate["median_ms"])


@pytest.mark.parametrize("name", ["prefix-streams", "llama4-prefix-limits"])
def test_prefix_stream_samples(name):
    reports = json.loads((ROOT / f"{name}-3060.json").read_text(encoding="utf-8"))
    if name == "llama4-prefix-limits":
        assert {tuple(r["winners"]) for r in reports.values()} == {(1, 0)}
        assert {r["expert_max_rows"] for r in reports.values()} == {None, 8, 64}
    else:
        assert len({r["family"] for r in reports.values()}) == 12
        assert reports["llama4"]["winners"] == reports["llama4_cuda"]["winners"]
    for data in reports.values():
        assert data["resident_hit"] == (data["family"] != "mllama")
        assert data["streams"] == 2
        assert set(data["measurements"]) == {"fork", "borrow", "side_streams"}
        for record in data["measurements"].values():
            samples = record["samples"]
            assert len(samples) == data["repeats"]
            assert record["median_ms"] == median(s["ms"] for s in samples)
            assert record["peak_increment_bytes"] == max(s["incremental_bytes"] for s in samples)
            assert all(s["max_error"] < 2e-5 for s in samples)
