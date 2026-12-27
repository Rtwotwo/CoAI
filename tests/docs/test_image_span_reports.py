"""Validate timing summaries, payload audits and predictions from archived span replays."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


ROOT = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"
PHASES = ("cold", "warm")
MEDIA = {"image", "projection", "pixel_mask", "pixel_values", "pixel_attention_mask"}


def _audit(item, field):
    observed = item[field]
    assert all(type(x) is int and x >= 0 for x in observed.values())
    assert sum(value for key, value in observed.items() if key in MEDIA) == item["media_bytes"]
    return item["media_bytes"]


def _check_medians(method, *, real=False):
    samples = method["samples"]
    assert len(samples) == 6
    for key in ("prepare_ms", "total_ms"):
        expected = method["median_" + key] if real else method["medians"][key]
        assert expected == median(s[key] for s in samples)
    for phase in PHASES:
        for key in ("submit_ms", "step_ms", "elapsed_ms", "first_step_ms" if real else "decode_ms"):
            times = [s[phase][key] for s in samples]
            assert all(0 < x < math.inf for x in times)
            expected = method[phase]["median_" + key] if real else method["medians"][phase][key]
            assert expected == median(times)
    for sample in samples:
        setup = sample["prepare_ms" if real else "setup_ms"]
        assert math.isclose(sample["total_ms"], setup + sum(sample[p]["elapsed_ms"] for p in PHASES))
        final = sample["cleared_prepared" if real else "prepared_after_clear"]
        assert final["tensor_bytes"] == final["images"] == 0
        assert final["released"] == final["prepared"] == 2
        assert final["uses"] == (8 if real else 20)


def test_synthetic_multi_image_spans():
    reports = json.loads((ROOT / "image-spans-3060.json").read_bytes())
    assert sorted(r["family"] for r in reports) == sorted(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.image_spans.v1"
        assert report["synthetic"] and report["device"] == "cuda"
        assert report["repeats"] == 6 and report["steps"] == 4
        assert report["question_length"] == 512 and report["page_size"] == 7
        assert report["max_logprob_error"] == {"prepared": 0., "spans": 0.}
        for key, order in report["image_order"].items():
            assert set(order) == {0, 1} and len(order) in (2, 3)
            assert report["media_starts"]["warm"][key][0] == 1 + report["media_starts"]["cold"][key][0]
        methods = report["measurements"]
        for name, method in methods.items():
            _check_medians(method)
            assert method["reuse_image_spans"] is (name == "spans")
            assert method["plan_on_cpu"] and method["batch_vision"]
            record = report["fingerprint_audit"][name]
            assert _audit(record["prepare"], "fingerprint_bytes") > 0
            for phase in PHASES:
                assert (_audit(record[phase]["submit"], "fingerprint_bytes") == 0) == (name == "spans")
                for step in ("step", "decode"):
                    assert not _audit(record[phase][step], "fingerprint_bytes")
        for a, b in zip(methods["prepared"]["samples"], methods["spans"]["samples"], strict=True):
            for i, phase in enumerate(PHASES, 1):
                for key in ("requests", "vision", "first_pages", "end_pages", "prepared"):
                    assert a[phase][key] == b[phase][key]
                assert b[phase]["matched_tokens"] == 511 and b[phase]["generated_tokens"] == 20
                assert b[phase]["end_pages"]["active_pages"] == 0
                assert b[phase]["prepared"]["uses"] == 10 * i
                assert b[phase]["vision"]["batches"] == 1


def test_released_smolvlm_checkpoint_spans():
    report = json.loads((ROOT / "smolvlm-spans-3060.json").read_bytes())
    ref = json.loads((ROOT / "smolvlm-vision-reference.json").read_bytes())
    assert report["schema"] == "coai.smolvlm_prepared_spans.v1"
    assert report["revision"] == ref["revision"] and report["sha256"] == ref["sha256"]
    assert report["parameters"] == 256_484_928 and report["device"] == "cuda"
    assert report["repeats"] == 6
    assert report["warmup_logits"] == {"rows": 41, "vocab_size": 49280, "max_abs_error": 0.}
    methods = report["measurements"]
    for name, method in methods.items():
        _check_medians(method, real=True)
        enabled = name == "spans"
        assert method["reuse_image_spans"] is enabled
        audit = method["fingerprint_bytes"]
        assert _audit(audit["prepare"], "by_kind") == (13 if enabled else 6.5) * (1 << 20)
        for phase in PHASES:
            requests = audit[phase]["media_bytes_by_request"]
            assert set(requests) == set(report["waves"][phase])
            assert sum(requests.values()) == _audit(audit[phase], "by_kind")
            assert set(requests.values()) == ({0} if enabled else {3_407_872})
    for a, b in zip(methods["registered"]["samples"], methods["spans"]["samples"], strict=True):
        assert a["requests"] == b["requests"]
        assert a["vision"] == b["vision"] and b["vision"]["hits"] == 4
        for phase in PHASES:
            assert a[phase]["pages"] == b[phase]["pages"]
        assert b["requests"].keys() == ref["cases"].keys()
        errors = []
        for name, row in b["requests"].items():
            expected = ref["cases"][name]
            assert row["tokens"] == expected["tokens"]
            errors.extend(abs(x - y) for x, y in zip(row["logprobs"], expected["logprobs"], strict=True))
        assert len(errors) == 41 and max(errors) == b["max_logprob_error"] <= 5e-4
