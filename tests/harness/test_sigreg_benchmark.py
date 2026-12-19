"""Reproducibility and decision boundaries for the SIGReg training benchmark."""

import json
import sys

import pytest
import torch

from coai.harness import SIGRegBenchmarkConfig, benchmark_sigreg
from coai.harness import bench, sigreg_benchmark


def _config(**kwargs):
    return SIGRegBenchmarkConfig(populations=3, samples=7, width=5, projections=9,
                                warmup=0, repeats=1, **kwargs)


@pytest.mark.parametrize("grid", ["legacy", "epps_pulley"])
def test_reference_and_measurement_preserve_rng(grid):
    before = torch.random.get_rng_state()
    with torch.no_grad():
        report = benchmark_sigreg(_config(quadrature=grid), [3, 9, 10])
    assert torch.equal(before, torch.random.get_rng_state())
    assert len(report["results"]) == 6
    assert report["recommendation"]["method"] in ("torch", "recompute")
    for row in report["results"]:
        if row["method"] == "cuda":
            assert row["status"] == "skipped" and not row["eligible"]
        else:
            assert row["eligible"] and row["status"] == "ok"
            assert row["loss"] == pytest.approx(report["reference_loss"], rel=1e-5)
            assert row["checks"]["max_grad_abs_error"] < row["checks"]["grad_limit"]
            assert row["peak_bytes"] is None and row["samples_per_second"] > 0
    json.dumps(report, allow_nan=False)


def test_correct_objective_with_wrong_derivative_cannot_win(monkeypatch):
    original = sigreg_benchmark.sigreg

    def broken(features, **kwargs):
        result = original(features, **kwargs)
        if kwargs["backend"] == "torch":
            return result
        return result.detach() + features.sum() * 0.

    monkeypatch.setattr(sigreg_benchmark, "sigreg", broken)
    report = benchmark_sigreg(_config(), [3])
    bad = report["results"][1]
    assert bad["checks"]["loss_abs_error"] <= bad["checks"]["loss_limit"]
    assert bad["status"] == "mismatch" and not bad["eligible"]
    assert report["recommendation"]["method"] == "torch"


def test_cli_and_exclusive_output(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "sigreg", "--samples", "5", "--width", "4",
                                     "--projections", "7", "--tile", "3", "--points", "8",
                                     "--warmup", "0", "--repeats", "1", "--output", str(path)])
    assert bench.main() == 0
    data = path.read_text()
    assert json.loads(data)["benchmark"] == "sigreg_fp32"
    with pytest.raises(SystemExit):
        bench.main()
    assert path.read_text() == data


def test_invalid_budget_and_tiles():
    with pytest.raises(ValueError):
        _config(budget_mib=16)
    with pytest.raises(ValueError):
        _config(points=4, quadrature="legacy")
    for tiles in ([], [0], [True]):
        with pytest.raises(ValueError):
            benchmark_sigreg(_config(), tiles)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
def test_cuda_budget_filter_keeps_all_trials():
    report = benchmark_sigreg(_config(device="cuda", budget_mib=1e-6), [9])
    assert report["recommendation"] is None
    for row in report["results"]:
        assert row["status"] == "ok" and row["peak_bytes"] > 1 and not row["eligible"]
