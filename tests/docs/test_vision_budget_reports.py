"""Recompute archived GPU metrics independently from raw paired trials."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


_DATA = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


def _read(name):
    return json.loads((_DATA / name).read_bytes())


def test_vision_budget_trials():
    reports = _read("vision-budget-3060.json")
    assert len(reports) == len({r["family"] for r in reports}) == 10
    assert {r["family"] for r in reports} <= set(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.vision_budget.v1"
        assert report["device"].startswith("cuda") and report["synthetic"]
        assert report["gpu"] and report["dtype"] == "torch.float32"
        assert report["repeats"] == 6 and report["warmup"] == 1
        assert report["question_length"] == 512 and report["page_size"] == 7
        methods = report["measurements"]
        reference = methods["count_only"]["samples"][0]
        n = report["projection_units"]
        size, patches = report["unit_input_bytes"], report["unit_patches"]
        for name, policy in methods.items():
            bounded = name == "capped"
            assert policy["max_vision_batch_bytes"] == (2 * size if bounded else None)
            assert policy["max_vision_batch_patches"] == (2 * patches if bounded else None)
            assert len(policy["samples"]) == report["repeats"]
            assert report["max_logprob_error"][name] <= report["logprob_atol"] <= 1e-5
            for phase in ("cold", "warm"):
                samples = [pair[phase] for pair in policy["samples"]]
                for key, value in policy["medians"][phase].items():
                    assert value == median(s[key] for s in samples)
                peak = max(s["first_incremental_peak_bytes"] for s in samples)
                assert peak == policy["peak_first_incremental_bytes"][phase] > 0
                for row in samples:
                    assert 0 < row["first_step_ms"] <= row["elapsed_ms"] < math.inf
                    assert row["baseline_bytes"] > 0
                    assert row["matched_tokens"] == (511 if phase == "warm" else 0)
                    assert row["computed_tokens"] + row["matched_tokens"] == report["prompt_tokens"]
                    assert row["tokens"] == reference[phase]["tokens"]
                    assert len(row["tokens"]) == len(row["logprobs"]) == report["steps"] + 1
                    for a, b in zip(row["logprobs"], reference[phase]["logprobs"], strict=True):
                        assert abs(a - b) <= report["logprob_atol"]
                    assert row["vision"]["misses"] == n
                    assert row["vision"]["hits"] == (n if phase == "warm" else 0)
                    work = row["work_info"]
                    assert work["images"] == n and work["batches"] == (n // 2 if bounded else 1)
                    assert work["input_bytes"] - work["padding_bytes"] == n * size
                    assert work["patches"] - work["padding_patches"] == n * patches
                    if bounded:
                        assert work["peak_input_bytes"] == 2 * size and work["peak_patches"] == 2 * patches
                        assert work["padding_patches"] == work["padding_bytes"] == 0
                    elif report["family"] in ("mistral3", "ministral3_vl"):
                        assert work["peak_input_bytes"] == 49152 and work["peak_patches"] == 256
            for pair in policy["samples"]:
                assert pair["warm"]["work_info"] == pair["cold"]["work_info"]


def test_smolvlm_vision_prefill_trials():
    report = _read("smolvlm-vision-prefill-3060.json")
    scores = _read("smolvlm-vision-budget-3060.json")
    reference = _read("smolvlm-multi-image-reference.json")
    assert report["schema"] == "coai.smolvlm_vision_prefill.v1" and report["case"] == "RBR"
    assert report["warmup"] == 1 and report["repeats"] == 6
    for key in ("revision", "sha256", "device", "gpu", "dtype", "parameters", "prompt_tokens", "torch"):
        assert report[key] == scores[key]
    baselines = set()
    for name, run in report["measurements"].items():
        rows = run["samples"]
        assert len(rows) == report["repeats"]
        assert run["limits"] == (scores["limits"] if name == "split" else {})
        assert run["median_ms"] == median(row["first_step_ms"] for row in rows)
        assert run["peak_bytes"] == max(row["first_incremental_peak_bytes"] for row in rows)
        for row in rows:
            baselines.add(row["baseline_bytes"])
            assert row["first_incremental_peak_bytes"] > 0 and 0 < row["first_step_ms"] < math.inf
            assert row["tokens"] == reference["cases"][report["case"]]["tokens"]
            assert row["work"] == scores[name]["work"]
            assert 0 <= row["max_logprob_error"] < 5e-4
    assert len(baselines) == 1 and min(baselines) > 0
