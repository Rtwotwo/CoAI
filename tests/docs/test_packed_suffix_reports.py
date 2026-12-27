"""Verify the recorded edit workload, counters, parity and reductions offline."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_packed_suffix_gpu_reports():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/packed-suffix-3060.json"
    reports = json.loads(path.read_bytes())
    assert sorted(row["family"] for row in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.packed_suffix.v1" and report["synthetic"]
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        assert report["images"] == 2 and report["question_length"] == 2048
        assert report["suffixes"] == [1, 7, 23, 47] and report["steps"] == 4 and report["page_size"] == 16
        methods = report["measurements"]
        assert set(methods) == {"serial", "packed"}
        reference = methods["serial"]["samples"][0]
        for name, method in methods.items():
            packed = name == "packed"
            assert method["direct_suffix"] and method["batch_suffix"] is packed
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
                assert 4 * item["matched_tokens"] + item["computed_tokens"] == sum(
                    width for key, width in report["prompt_tokens"].items() if key != "original"
                )
                assert item["computed_tokens"] >= sum(report["suffixes"])
                assert item["direct_columns"] == item["computed_tokens"]
                assert item["restored_columns"] == 0
                assert item["completed"] == 4 and item["cancelled"] == 1
                assert item["generated_tokens"] == 22
                pages, final = item["first_pages"], item["end_pages"]
                assert pages["partial_hits"] == pages["direct_hits"] == 4
                assert pages["suffix_batches"] == int(packed) and pages["suffix_rows"] == 4 * int(packed)
                assert pages["padding_columns"] == 0
                assert pages["borrowed_pages"] > 0
                assert final["active_pages"] == final["borrowed_pages"] == final["idle_pages"] == 0
                for request, count in (("original", 2), ("edit0", 5), ("edit1", 5), ("edit2", 5), ("edit3", 5)):
                    expected = reference["requests"][request]
                    row = item["requests"][request]
                    assert row["tokens"] == expected["tokens"] and len(row["tokens"]) == count
                    assert len(row["logprobs"]) == count
                    for score, target in zip(row["logprobs"], expected["logprobs"], strict=True):
                        assert abs(score - target) <= 3e-5
                        worst = max(worst, abs(score - target))
            assert worst <= report["max_logprob_error"][name] <= 3e-5


def test_pinned_smolvlm_edits_against_transformers():
    folder = Path(__file__).resolve().parents[2] / "docs/benchmarks"
    ref = json.loads((folder / "smolvlm-edits-reference.json").read_bytes())
    report = json.loads((folder / "smolvlm-edits-3060.json").read_bytes())
    assert report["schema"] == "coai.smolvlm_edits.v1"
    assert report["parameters"] == 256484928 and report["steps"] == 6
    assert ref["revision"] == report["revision"] == "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
    assert ref["sha256"] == report["sha256"] and ref["transformers"] == "4.57.3"
    for name in ("serial", "packed"):
        method = report["measurements"][name]
        assert len(method["samples"]) == report["repeats"] == 5
        for key in ("elapsed_ms", "first_step_ms"):
            assert median(r[key] for r in method["samples"]) == method["median_" + key]
        for run in method["samples"]:
            assert run["pages"]["suffix_rows"] == (4 if name == "packed" else 0)
            assert run["pages"]["direct_hits"] == 4 and not run["pages"]["active_pages"]
            assert run["requests"].keys() == ref["cases"].keys()
            worst = 0.
            for key, row in run["requests"].items():
                n = 2 if key == "original" else 6
                target = ref["cases"][key]
                assert row["tokens"] == target["tokens"][:n]
                assert len(row["logprobs"]) == n
                if key != "original":
                    assert row["matched_tokens"] == 76 >= target["image_end"]
                for x, y in zip(row["logprobs"], target["logprobs"][:n], strict=True):
                    assert abs(x - y) < 5e-4
                    worst = max(worst, abs(x - y))
            assert worst == run["max_logprob_error"] <= method["max_logprob_error"] < 5e-4
