"""Recompute medians, compare streams and audit image lifetimes without a GPU."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


REPORTS = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


def _pairs(report, *, checkpoint):
    policies = report["measurements"]
    assert set(policies) == {"raw", "prepared"}
    assert report["device"] == "cuda" and report["repeats"] == 5
    for name, policy in policies.items():
        samples = policy["samples"]
        assert len(samples) == report["repeats"]
        assert policy["plan_on_cpu"] and policy["batch_vision"] and policy["batch_suffix"]
        assert policy["max_prepared_image_bytes"] == (32 << 20 if name == "prepared" else 0)
        for key in ("prepare_ms", "total_ms"):
            expected = policy["median_" + key] if checkpoint else policy["medians"][key]
            assert median(s[key] for s in samples) == expected
        for phase in ("cold", "warm"):
            for key in ("submit_ms", "step_ms", "elapsed_ms"):
                values = [s[phase][key] for s in samples]
                assert all(0 < x < math.inf for x in values)
                expected = policy[phase]["median_" + key] if checkpoint else policy["medians"][phase][key]
                assert median(values) == expected
        for sample in samples:
            expected_ms = sample["prepare_ms"] + sample["cold"]["elapsed_ms"] + sample["warm"]["elapsed_ms"]
            assert math.isclose(sample["total_ms"], expected_ms)
            final = sample["cleared_prepared" if checkpoint else "prepared_after_clear"]
            assert final["tensor_bytes"] == final["images"] == 0
            expected = 2 if name == "prepared" else 0
            assert final["prepared"] == final["released"] == expected
            assert final["uses"] == 4 * expected
            assert (sample["prepare_ms"] > 0) == bool(expected)
    return zip(policies["raw"]["samples"], policies["prepared"]["samples"], strict=True)


def test_prepared_image_fixtures():
    reports = json.loads((REPORTS / "prepared-images-3060.json").read_bytes())
    assert sorted(r["family"] for r in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.prepared_images.v1" and report["synthetic"]
        assert report["question_length"] == 512 and report["page_size"] == 7
        assert report["max_logprob_error"] == {"raw": 0., "prepared": 0.}
        for raw, prepared in _pairs(report, checkpoint=False):
            for i, phase in enumerate(("cold", "warm"), 1):
                a, b = raw[phase], prepared[phase]
                assert a["requests"] == b["requests"]
                assert a["first_pages"] == b["first_pages"]
                assert a["end_pages"] == b["end_pages"]
                assert a["vision"] == b["vision"]
                assert b["vision"]["hits"] == 4 * (i - 1)
                assert b["prepared"]["uses"] == 4 * i
                assert b["matched_tokens"] == 511 and b["end_pages"]["active_pages"] == 0


def test_prepared_checkpoint_against_reference():
    report = json.loads((REPORTS / "smolvlm-prepared-3060.json").read_bytes())
    reference = json.loads((REPORTS / "smolvlm-vision-reference.json").read_bytes())
    assert report["schema"] == "coai.smolvlm_prepared.v1"
    assert report["revision"] == reference["revision"] and report["sha256"] == reference["sha256"]
    assert report["warmup_logits"] == {"rows": 41, "vocab_size": 49280, "max_abs_error": 0.}
    for raw, prepared in _pairs(report, checkpoint=True):
        assert raw["requests"] == prepared["requests"]
        assert raw["vision"] == prepared["vision"]
        assert prepared["vision"]["hits"] == 4 and prepared["cleared_vision"]["images"] == 0
        assert prepared["initial_prepared"]["tensor_bytes"] == 6_816_896
        assert prepared["cold_prepared"]["uses"] == 4 and prepared["prepared"]["uses"] == 8
        assert prepared["released"]["completed"] == 9 and prepared["released"]["active_kv_bytes"] == 0
        for phase in ("cold", "warm"):
            assert raw[phase]["pages"] == prepared[phase]["pages"]
        assert prepared["requests"].keys() == reference["cases"].keys()
        errors = []
        for name, row in prepared["requests"].items():
            expected = reference["cases"][name]
            assert row["tokens"] == expected["tokens"]
            errors.extend(abs(a - b) for a, b in zip(row["logprobs"], expected["logprobs"], strict=True))
        assert len(errors) == 41 and max(errors) == prepared["max_logprob_error"] <= 5e-4
