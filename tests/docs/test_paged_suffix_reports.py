"""Verify the recorded edit workload, counters, parity and reductions offline."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_paged_suffix_gpu_reports():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/paged-suffix-3060.json"
    reports = json.loads(path.read_bytes())
    assert sorted(row["family"] for row in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.paged_suffix.v1" and report["synthetic"]
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        assert report["images"] == 2 and report["question_length"] == 2048
        assert report["suffix"] == 13 and report["steps"] == 4 and report["page_size"] == 16
        methods = report["measurements"]
        assert set(methods) == {"restored", "direct"}
        reference = methods["restored"]["samples"][0]
        for name, method in methods.items():
            direct = name == "direct"
            assert method["direct_suffix"] is direct
            assert method["decode_backend"] == "paged_cuda" and method["share_prefix_pages"]
            samples = method["samples"]
            assert len(samples) == report["repeats"] == 5
            for key in ("elapsed_ms", "first_step_ms"):
                assert method["median_" + key] == median(item[key] for item in samples)
            for prefix in ("", "first_"):
                assert method["peak_" + prefix + "incremental_bytes"] == max(
                    item[prefix + "incremental_peak_bytes"] for item in samples
                )
            worst = 0.
            for item in samples:
                assert 0 < item["first_step_ms"] <= item["elapsed_ms"] < math.inf
                assert 0 < item["first_incremental_peak_bytes"] <= item["incremental_peak_bytes"]
                assert item["pool_bytes"] == report["limits"]["max_kv_bytes"]
                assert item["active_kv_bytes"] == reference["active_kv_bytes"]
                assert item["baseline_bytes"] >= item["pool_bytes"]
                assert item["matched_tokens"] == reference["matched_tokens"] >= report["media_end"]
                assert item["matched_tokens"] + item["computed_tokens"] == report["prompt_tokens"]
                assert item["computed_tokens"] >= report["suffix"]
                assert item["direct_columns"] == (item["computed_tokens"] if direct else 0)
                assert item["restored_columns"] == (0 if direct else item["matched_tokens"])
                assert item["completed"] == item["cancelled"] == 1
                assert item["generated_tokens"] == 7
                pages, final = item["first_pages"], item["end_pages"]
                assert pages["partial_hits"] == 1 and pages["direct_hits"] == int(direct)
                assert pages["borrowed_pages"] > 0
                assert final["active_pages"] == final["borrowed_pages"] == final["idle_pages"] == 0
                for request, count in (("original", 2), ("edited", 5)):
                    expected = reference["requests"][request]
                    row = item["requests"][request]
                    assert row["tokens"] == expected["tokens"] and len(row["tokens"]) == count
                    assert len(row["logprobs"]) == count
                    for score, target in zip(row["logprobs"], expected["logprobs"], strict=True):
                        assert abs(score - target) <= 3e-5
                        worst = max(worst, abs(score - target))
            assert worst <= report["max_logprob_error"][name] <= 3e-5
