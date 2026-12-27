"""Keep archived transfer audits and reported medians reproducible offline."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


REPORTS = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


def _transfers(audit):
    for phase in ("cold", "warm"):
        device, host = (audit[name][phase] for name in ("device", "host"))
        assert not any(host["submit"].values())
        assert device["submit"]["h2d_bytes"] > 0 and device["submit"]["d2h_bytes"] > 0
        assert host["step"] == device["step"]
        for policy in (device, host):
            for section in ("submit", "step"):
                counts = policy[section]
                assert set(counts) == {"h2d_bytes", "d2h_bytes", "h2d_calls", "d2h_calls"}
                assert all(type(n) is int and n >= 0 for n in counts.values())
    # Both policies keep two projections. The second wave transfers IDs
    # but never sends the two images to the tower again.
    for name in ("device", "host"):
        assert audit[name]["warm"]["step"]["h2d_bytes"] < audit[name]["cold"]["step"]["h2d_bytes"]


def _streams(actual, reference, tolerance):
    assert actual.keys() == reference.keys()
    worst = 0.
    for name, row in actual.items():
        expected = reference[name]
        assert row["tokens"] == expected["tokens"]
        assert len(row["tokens"]) == len(row["logprobs"])
        for value, target in zip(row["logprobs"], expected["logprobs"], strict=True):
            assert abs(value - target) <= tolerance
            worst = max(worst, abs(value - target))
    return worst


def test_planning_audit_per_architecture():
    reports = json.loads((REPORTS / "host-planning-3060.json").read_bytes())
    assert sorted(r["family"] for r in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.host_planning.v1" and report["synthetic"]
        assert report["question_length"] == 512 and report["page_size"] == 7
        assert report["device"] == "cuda" and report["unique_images"] == 2
        assert report["steps"] == 4 and report["images"] == 4
        _transfers(report["transfer_audit"])
        methods = report["measurements"]
        assert set(methods) == {"host", "device"}
        for name, policy in methods.items():
            assert policy["plan_on_cpu"] is (name == "host")
            samples = policy["samples"]
            assert len(samples) == report["repeats"] == 5
            for i, phase in enumerate(("cold", "warm"), 1):
                baseline = methods["device"]["samples"][0][phase]["requests"]
                for field in ("submit_ms", "step_ms", "elapsed_ms"):
                    values = [s[phase][field] for s in samples]
                    assert all(0 < x < math.inf for x in values)
                    assert policy["medians"][phase][field] == median(values)
                for pair in samples:
                    item = pair[phase]
                    assert item["matched_tokens"] == 511
                    assert item["generated_tokens"] == 22 and item["completed"] == 4 * i
                    assert item["vision"]["hits"] == 4 * (i - 1)
                    assert item["vision"]["batches"] == 1 and item["vision"]["coalesced"] == 2
                    assert item["first_pages"]["suffix_rows"] == i * 4
                    assert item["end_pages"]["active_pages"] == 0
                    err = _streams(item["requests"], baseline, 3e-5)
                    assert err <= report["max_logprob_error"][name] <= 3e-5


def test_checkpoint_planning_audit():
    report = json.loads((REPORTS / "smolvlm-planning-3060.json").read_bytes())
    ref = json.loads((REPORTS / "smolvlm-vision-reference.json").read_bytes())
    assert report["schema"] == "coai.smolvlm_planning.v1"
    assert report["device"] == "cuda" and report["parameters"] == 256_484_928
    assert report["revision"] == ref["revision"] and report["sha256"] == ref["sha256"]
    methods = report["measurements"]
    assert set(methods) == {"device", "host"}
    _transfers({key: m["transfers"] for key, m in methods.items()})
    for name, method in methods.items():
        samples = method["samples"]
        assert method["plan_on_cpu"] is (name == "host")
        assert len(samples) == report["repeats"] == 5
        for phase in ("cold", "warm"):
            for field in ("submit_ms", "step_ms", "elapsed_ms", "first_step_ms"):
                values = [s[phase][field] for s in samples]
                assert all(0 < x < math.inf for x in values)
                assert median(values) == method[phase]["median_" + field]
        for sample in samples:
            assert sample["released"]["completed"] == 9 and not sample["released"]["active_kv_bytes"]
            assert sample["vision"]["hits"] == 4 and sample["cleared_vision"]["tensor_bytes"] == 0
            assert sample["warm"]["vision_delta"]["batches"] == 0
            assert sample["max_logprob_error"] == _streams(sample["requests"], ref["cases"], 5e-4)
        assert method["max_logprob_error"] == max(s["max_logprob_error"] for s in samples)
