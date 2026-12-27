"""Check the recorded GPU runs against the report contract, independent of speed."""

import json
import math
from pathlib import Path
from statistics import median

from coai.generation.prefill_inputs import PREFILL_FAMILIES


def test_all_registered_families_have_comparable_samples():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/image-planning-3060.json"
    reports = json.loads(path.read_bytes())
    assert [r["family"] for r in reports] == list(PREFILL_FAMILIES)
    for report in reports:
        assert report["schema"] == "coai.image_planning.v1" and report["synthetic"]
        assert report["device"] == "cuda" and report["gpu"]
        assert report["repeats"] == 6 and report["warmup"] == 1
        assert report["question_length"] == 512 and report["steps"] == 4
        assert report["page_size"] == 7 and report["images"] == 10
        methods = report["measurements"]
        reference = methods["private"]["samples"][0]
        metadata = {k: v for k, v in methods["private"].items()
                    if k not in {"samples", "medians", "share_queued_images"}}
        total = report["assembly_audit"]["private"]["media_assembly_bytes"]
        peak = report["assembly_audit"]["private"]["media_assembly_peak"]
        assert 0 < peak < total
        assert report["assembly_audit"]["shared"] == dict(media_assembly_bytes=0, media_assembly_peak=0)
        for key, method in methods.items():
            shared = key == "shared"
            assert method["share_queued_images"] == shared
            assert all(method[k] == v for k, v in metadata.items())
            samples = method["samples"]
            assert len(samples) == report["repeats"]
            for field in ("total_ms", "prepare_ms", "submit_ms", "step_ms", "decode_ms"):
                values = [s[field] for s in samples]
                assert all(0 < t < math.inf for t in values)
                assert median(values) == method["medians"][field]
            for sample in samples:
                assert math.isclose(sample["total_ms"], sum(sample[f"{stage}_ms"]
                                    for stage in ("prepare", "submit", "step", "decode")))
                for field in ("requests", "first_pages", "end_pages", "vision", "prepared"):
                    assert sample[field] == reference[field]
                assert sample["prepared_after_clear"]["tensor_bytes"] == 0
                assert sample["generated_tokens"] == 20 and sample["completed"] == 4
                assert sample["matched_tokens"] == 511 and sample["prefill_strategy"] == "packed_suffix"
                assert sample["retained_host_bytes"] == sample["waiting_bytes"] + sample["prepared"]["tensor_bytes"]
                assert sample["queued"]["avoided_bytes"] == (total if shared else 0)
                assert sample["waiting_bytes"] + sample["queued"]["avoided_bytes"] == reference["waiting_bytes"]
                if shared:
                    assert sample["waiting_bytes"] == 9 * sum(report["prompt_tokens"].values())


def test_precision_and_long_context_archive():
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/image-planning-precision-3060.json"
    reports = json.loads(path.read_bytes())
    conditions = (("torch.float16", 257), ("torch.bfloat16", 257), ("torch.float32", 4096))
    expected = {(family, dtype, length) for family in PREFILL_FAMILIES for dtype, length in conditions}
    assert len(reports) == len(expected)
    assert {(r["family"], r["dtype"], r["question_length"]) for r in reports} == expected
    for r in reports:
        private, = r["measurements"]["private"]["samples"]
        shared, = r["measurements"]["shared"]["samples"]
        assert private["requests"] == shared["requests"]
        assert private["first_pages"] == shared["first_pages"] and private["vision"] == shared["vision"]
        assert shared["matched_tokens"] == r["question_length"] // 16 * 16
        assert shared["generated_tokens"] == 20
        assert r["assembly_audit"]["shared"]["media_assembly_bytes"] == 0
        assert r["assembly_audit"]["private"]["media_assembly_bytes"] == shared["queued"]["avoided_bytes"]
        serial = r["family"] == "llama4" and r["dtype"] == "torch.bfloat16"
        assert shared["prefill_strategy"] == ("shared_pages" if serial else "packed_suffix")
        assert shared["vision"]["batches"] == (shared["vision"]["misses"] if serial else 1)
