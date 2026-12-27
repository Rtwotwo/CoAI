"""Validate the raw GPU trace without requiring a CUDA device in CI."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_fixed_budget_image_page_comparison():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/shared-pages-3060.json"
    reports = json.loads(path.read_bytes())
    assert sorted(r["family"] for r in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.shared_pages.v1" and report["synthetic"]
        assert report["question_length"] == 512 and report["steps"] == 5
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        width = report["prompt_tokens"]
        page = report["page_size"]
        count = report["requests"]
        budget = report["limits"]["max_kv_bytes"]
        assert (page, count) == (16, 4)
        unit = report["bytes_per_token"] * page
        borrowed = (count - 1) * (width // page)
        reference = report["measurements"]["private"]["samples"][0]["requests"]
        for kind, group in report["measurements"].items():
            shared = kind == "shared"
            assert group["decode_backend"] == "paged_cuda"
            assert group["share_prefix_pages"] is shared
            samples = group["samples"]
            assert len(samples) == report["repeats"] == 3
            for field in ("elapsed_ms", "first_step_ms"):
                assert group["median_" + field] == median(s[field] for s in samples)
            worst = 0.
            for sample in samples:
                assert 0 < sample["first_step_ms"] <= sample["elapsed_ms"] < math.inf
                assert sample["pool_bytes"] == budget and not sample["resident_bytes"]
                assert sample["active_kv_bytes"] == budget - (borrowed * unit if shared else 0)
                assert sample["generated_tokens"] == 25
                if shared:
                    first, end = sample["first_pages"], sample["end_pages"]
                    assert first["borrowed_pages"] == borrowed
                    assert first["logical_pages"] == first["active_pages"] + borrowed
                    assert end["cold_forwards"] == 1 and end["full_hits"] == count
                    assert end["active_pages"] == end["idle_pages"] == 0
                assert set(sample["requests"]) == {"0", "1", "2", "3", "late"}
                for name, request in sample["requests"].items():
                    target = reference[name]
                    n = 1 if name == report["cancelled_id"] else 6
                    assert request["tokens"] == target["tokens"] and len(request["tokens"]) == n
                    assert request["matched_tokens"] == [width if shared and name != "0" else 0] * n
                    assert len(request["logprobs"]) == n
                    for a, b in zip(request["logprobs"], target["logprobs"], strict=True):
                        assert math.isfinite(a) and abs(a - b) < 3e-5
                        worst = max(worst, abs(a - b))
            # The recorded maximum also includes the untimed warm-up.
            assert worst <= report["max_logprob_error"][kind] < 3e-5
