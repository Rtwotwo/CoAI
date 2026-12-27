"""Cross-check the published paired GPU runs without an NVIDIA device."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_raw_shared_prefill_traces():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/shared-prefill-3060.json"
    reports = json.loads(path.read_bytes())
    assert sorted(row["family"] for row in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.shared_prefill.v1" and report["synthetic"]
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        assert report["question_lengths"] == [256, 384, 512]
        assert report["repeats"] == report["steps"] == 5
        assert report["requests"] == 4 and report["page_size"] == 16
        widths = report["prompt_lengths"]
        methods = report["measurements"]
        assert set(methods) == {"serial", "batched"}
        reference = methods["serial"]["samples"][0]
        for name, method in methods.items():
            batched = name == "batched"
            assert method["batch_shared_prefill"] is batched
            assert method["decode_backend"] == "paged_cuda" and method["share_prefix_pages"]
            samples = method["samples"]
            assert len(samples) == 5
            for key in ("elapsed_ms", "first_step_ms"):
                assert method["median_" + key] == median(item[key] for item in samples)
            for item in samples:
                assert 0 < item["first_step_ms"] <= item["elapsed_ms"] < math.inf
                assert item["pool_bytes"] == report["limits"]["max_kv_bytes"]
                assert item["active_kv_bytes"] == reference["active_kv_bytes"]
                pages, final = item["first_pages"], item["end_pages"]
                assert pages["cold_forwards"] == (1 if batched else 3)
                assert pages["batched_rows"] == (3 if batched else 0)
                assert pages["padding_columns"] == (3 * max(widths) - sum(widths) if batched else 0)
                assert item["first_prefill_tokens"] == sum(widths) + pages["padding_columns"]
                assert item["late_prefill_tokens"] == 0 and final["full_hits"] == 2
                assert final["active_pages"] == final["idle_pages"] == 0
                assert item["generated_tokens"] == 25
                assert set(item["requests"]) == {"0", "1", "2", "3", "late"}
                for key, row in item["requests"].items():
                    expected = reference["requests"][key]
                    n = 1 if key == "0" else 6
                    assert row["tokens"] == expected["tokens"] and len(row["tokens"]) == n
                    assert row["matched_tokens"] == [widths[0] if key in ("3", "late") else 0] * n
                    assert len(row["logprobs"]) == n
                    for a, b in zip(row["logprobs"], expected["logprobs"], strict=True):
                        assert abs(a - b) <= report["max_logprob_error"][name] <= 3e-5
