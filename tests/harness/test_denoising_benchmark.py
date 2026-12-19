"""Command, numerical checks and allocation gates for masked projection trials."""

import json
import sys

import pytest
import torch

from coai.harness import DenoisingBenchmarkConfig, benchmark_denoising
from coai.harness import bench, denoising_benchmark


def _config(**options):
    settings = dict(tokens=36, batch=3, vocab=13, mask_id=5, width=7, warmup=0, repeats=1)
    return DenoisingBenchmarkConfig(**{**settings, **options})


@pytest.mark.parametrize("family", ["llada", "bd3lm"])
@pytest.mark.parametrize("probability", [1., .3])
def test_reference_and_both_gradients(family, probability):
    rng = torch.random.get_rng_state()
    config = _config(family=family, probability=probability)
    with torch.no_grad():
        report = benchmark_denoising(config, [(5, 4), (5, 4), (100, 100)])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert report["excluded_index"] == (None if family == "llada" else 5)
    assert 0 < report["selected_tokens"] <= 36
    assert report["recommendation"] is not None
    assert [r["method"] for r in report["results"]] == ["dense", "selected", "tiled", "tiled"]
    assert report["results"][-1]["tile"] == [report["selected_tokens"], 13]
    for row in report["results"]:
        assert row["eligible"] and row["status"] == "ok"
        assert row["checks"]["weight_grad"]["passed"]
        assert row["checks"]["features_grad"]["passed"]
        assert row["loss"] == pytest.approx(report["reference_loss"], rel=1e-5)
    json.dumps(report, allow_nan=False)


def test_equal_loss_wrong_projector_gradient_is_not_recommended(monkeypatch):
    policy = denoising_benchmark.MaskedDiffusionLoss
    original = policy.forward

    def broken(self, x, head, *args, **kwargs):
        result = original(self, x, head.detach(), *args, **kwargs)
        return result + head.sum() * 0.

    monkeypatch.setattr(policy, "forward", broken)
    report = benchmark_denoising(_config(), [(5, 4)])
    assert report["recommendation"]["method"] == "dense"
    for row in report["results"][1:]:
        assert row["status"] == "mismatch" and not row["eligible"]
        assert row["checks"]["loss"]["passed"] and not row["checks"]["weight_grad"]["passed"]


def test_cli_preserves_previous_report(monkeypatch, tmp_path):
    target = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "denoise", "--tokens", "32", "--batch", "2",
                                     "--vocab", "7", "--mask-id", "0", "--width", "6", "--family", "bd3lm",
                                     "--tile", "5x3", "--warmup", "0", "--repeats", "1", "--output", str(target)])
    assert bench.main() == 0
    data = target.read_text()
    assert json.loads(data)["benchmark"] == "masked_diffusion_fp32"
    with pytest.raises(SystemExit):
        bench.main()
    assert target.read_text() == data


def test_invalid_masks_and_shapes():
    for bad in (dict(family="unknown"), dict(vocab=1), dict(mask_id=13), dict(batch=5),
                dict(probability=0.), dict(probability=float("nan"))):
        with pytest.raises(ValueError):
            _config(**bad)
    with pytest.raises(ValueError, match="no positions"):
        benchmark_denoising(_config(probability=1e-10))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocation budget")
def test_budget_filter_and_skipped_matrices():
    report = benchmark_denoising(_config(device="cuda", budget_mib=1e-6), [(4, 4)])
    assert report["recommendation"] is None
    dense, selected, tiled = report["results"]
    assert dense["status"] == selected["status"] == "skipped"
    assert tiled["status"] == "ok" and not tiled["eligible"]
