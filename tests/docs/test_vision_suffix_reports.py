"""Verify the recorded edit workload, counters, parity and reductions offline."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_vision_suffix_gpu_reports():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/vision-suffix-3060.json"
    reports = json.loads(path.read_bytes())
    assert sorted(row["family"] for row in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.vision_suffix.v1" and report["synthetic"]
        assert report["device"] == "cuda" and "3060" in report["gpu"]
        assert report["images"] == 4 and report["unique_images"] == 2 and report["question_length"] == 512
        assert report["suffixes"] == [1, 7, 23, 47] and report["steps"] == 4 and report["page_size"] == 7
        methods = report["measurements"]
        assert set(methods) == {"serial", "batched"}
        reference = methods["serial"]["samples"][0]
        for name, method in methods.items():
            batched = name == "batched"
            assert method["direct_suffix"] and method["batch_suffix"]
            assert method["batch_vision"] is batched and method["vision_cache_bytes"] == 0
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
                assert item["matched_tokens"] == reference["matched_tokens"] == 511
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
                assert pages["suffix_batches"] == 1 and pages["suffix_rows"] == 4
                if batched:
                    assert not item["parent_vision"]["batches"]
                    info = item["vision"]
                    assert info["misses"] == info["coalesced"] == info["peak_batch_images"] == 2
                    assert info["batches"] == 1 and info["tensor_bytes"] == info["hits"] == 0
                else:
                    assert item["vision"] is item["parent_vision"] is None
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


def test_smolvlm_vision_replays_match_pinned_token_streams():
    directory = Path(__file__).resolve().parents[2] / "docs/benchmarks"
    ref = json.loads((directory / "smolvlm-vision-reference.json").read_bytes())
    report = json.loads((directory / "smolvlm-vision-3060.json").read_bytes())
    assert report["schema"] == "coai.smolvlm_vision.v1" and ref["transformers"] == "4.57.3"
    assert report["parameters"] == 256_484_928 and report["device"] == "cuda"
    assert report["revision"] == ref["revision"] == "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
    assert report["sha256"] == ref["sha256"] and all(len(h) == 64 for h in ref["sha256"].values())
    assert set(ref["cases"]) == {"parent", *"ABCDEFGH"}
    assert sum(len(row["tokens"]) for row in ref["cases"].values()) == 41
    assert set(report["measurements"]) == {"serial", "batched"}
    for name, method in report["measurements"].items():
        samples = method["samples"]
        assert len(samples) == report["repeats"] == 5
        for phase in ("cold", "warm"):
            for key in ("elapsed_ms", "first_step_ms"):
                assert method[phase]["median_" + key] == median(s[phase][key] for s in samples)
        for sample in samples:
            assert sample["released"]["completed"] == 9
            assert not any(sample["released"][key] for key in ("active_kv_bytes", "waiting_bytes", "resident_bytes"))
            assert sample["requests"].keys() == ref["cases"].keys()
            worst = 0.
            for case, row in sample["requests"].items():
                expected = ref["cases"][case]
                assert row["tokens"] == expected["tokens"]
                assert row["matched_tokens"] == (0 if case == "parent" else 128)
                for p, q in zip(row["logprobs"], expected["logprobs"], strict=True):
                    assert abs(p - q) < 5e-4
                    worst = max(worst, abs(p - q))
            assert worst == sample["max_logprob_error"]
            for i, phase in enumerate(("cold", "warm"), 1):
                wave = sample[phase]
                assert 0 < wave["first_step_ms"] <= wave["elapsed_ms"] < math.inf
                assert 0 < wave["first_incremental_peak_bytes"] <= wave["incremental_peak_bytes"]
                assert wave["pages"]["suffix_batches"] == i
                assert wave["pages"]["suffix_rows"] == 4 * i
            if name == "batched":
                assert sample["cold"]["vision_delta"] == dict(misses=2, coalesced=2, batches=1, hits=0)
                assert sample["warm"]["vision_delta"] == dict(misses=0, coalesced=0, batches=0, hits=4)
                assert sample["vision"]["tensor_bytes"] == 294_912
                assert sample["cleared_vision"]["tensor_bytes"] == 0
        assert method["max_logprob_error"] == max(s["max_logprob_error"] for s in samples)
