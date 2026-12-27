"""Recompute timing, allocation and cache work from the actual CUDA traces."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DATA = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


@pytest.mark.parametrize("size", (128, 512))
def test_before_after_anyres_query_reports(size):
    """Only compare allocation deltas within a phase with equal resident memory."""
    prompt = 2611
    phases = ("projected", "cold", "text_edit", "pixel_edit", "restore")
    references = {}
    records = []
    for prefix in ("", "implicit-"):
        report = json.loads((DATA / f"anyres-queries-{prefix}{size}-3060.json").read_bytes())
        records.append(report)
        assert report["schema"] == "coai.anyres_queries.v1" and report["synthetic"]
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        assert report["dtype"] == "torch.float32" and report["family"] == "llava_next"
        assert (report["prompt_tokens"], report["first_image_end"]) == (prompt, 1297)
        assert (report["seed"], report["shared_text_tokens"], report["steps"]) == (314, 512, 4)
        assert (report["tile_size"], report["max_tiles"], report["query_chunk_size"]) == (64, 2, size)
        assert report["repeats"] == len(report["schedule"]) == 6
        order = ["eager", "sdpa", "tiled"]
        for scheduled in report["schedule"]:
            assert scheduled == order
            order = order[1:] + order[:1]
        for name in order:
            model = report["measurements"][name]
            assert model["text_query_chunk_size"] == (size if name == "tiled" else None)
            assert model["attention_backend"] == ("eager" if name == "eager" else "sdpa")
            assert max(model["max_full_logit_error"].values()) < 3e-5
            assert len(model["trials"]) == 6
            for phase, matched, misses in zip(phases, (0, 0, 1297, 1298, prompt), (0, 8, 0, 2, 0), strict=True):
                trials = [row[phase] for row in model["trials"]]
                summary = model["summary"][phase]
                assert summary["median_ms"] == median(t["elapsed_ms"] for t in trials)
                for stat in ("incremental_peak_bytes", "max_logit_error", "max_kv_error"):
                    assert summary[stat] == max(t[stat] for t in trials)
                for trial in trials:
                    assert math.isfinite(trial["elapsed_ms"]) and trial["elapsed_ms"] > 0
                    assert trial["baseline_bytes"] > 0 and trial["incremental_peak_bytes"] > 0
                    assert max(trial["max_logit_error"], trial["max_kv_error"]) < 3e-5
                    assert len(trial["tokens"]) == 5
                    assert trial["tokens"] == references.setdefault(phase, trial["tokens"])
                    if phase == "projected":
                        assert trial["usage"] is None
                    else:
                        assert trial["usage"]["matched_tokens"] == [matched]
                        assert trial["usage"]["tile_misses"] == misses
        for phase in phases:
            assert len({trial[phase]["baseline_bytes"] for item in report["measurements"].values()
                        for trial in item["trials"]}) == 1
    before, after = records
    assert before["text_config"] == after["text_config"] and before["gpu"] == after["gpu"]
    for phase in ("projected", "cold", "text_edit", "pixel_edit"):
        old = before["measurements"]["sdpa"]["summary"][phase]["incremental_peak_bytes"]
        new = after["measurements"]["sdpa"]["summary"][phase]["incremental_peak_bytes"]
        assert new < old
