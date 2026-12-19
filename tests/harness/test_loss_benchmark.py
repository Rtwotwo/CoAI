"""Reproducibility and guardrails for vocabulary-loss experiments."""

import json
import sys

import pytest
import torch

from coai.harness import LossBenchmarkConfig, benchmark_loss
from coai.harness import bench, loss_benchmark


def _tiny(**kwargs):
    return LossBenchmarkConfig(tokens=13, vocab=19, width=7, warmup=0, repeats=2, **kwargs)


def test_correctness_latency_and_rng_isolation():
    original = torch.random.get_rng_state()
    result = benchmark_loss(_tiny(), [(5, 7), (24, 32), (13, 19)])
    assert torch.equal(original, torch.random.get_rng_state())
    assert [r["tile"] for r in result["results"]] == [None, [5, 7], [13, 19]]
    for item in result["results"]:
        assert item["status"] == "ok" and item["eligible"]
        assert item["peak_bytes"] is None
        assert item["tokens_per_second"] > 0
        assert len(item["elapsed_ms"]) == 2
        assert set(item["checks"]) == {"loss", "features_grad", "weight_grad"}
        assert all(check["passed"] for check in item["checks"].values())
    winner = result["recommendation"]
    assert winner["median_ms"] == min(r["median_ms"] for r in result["results"])
    json.dumps(result, allow_nan=False)


def test_bad_backward_is_disqualified_even_when_loss_matches(monkeypatch):
    real = loss_benchmark.linear_cross_entropy

    def wrong_backward(x, weight, labels, **options):
        value = real(x, weight, labels, **options)
        return value.detach() + (value - value.detach()) * 2

    monkeypatch.setattr(loss_benchmark, "linear_cross_entropy", wrong_backward)
    result = benchmark_loss(_tiny(), [(2, 4)])
    tiled = result["results"][1]
    assert tiled["checks"]["loss"]["passed"]
    assert not tiled["checks"]["weight_grad"]["passed"]
    assert not tiled["eligible"] and tiled["status"] == "mismatch"
    assert result["recommendation"]["method"] == "dense"


def test_scalar_reference_is_not_rounded_to_the_candidate_precision():
    delta = 2.0 ** -26
    grad = torch.zeros(1)
    ok, checks = loss_benchmark._errors((torch.tensor(1.), grad, grad), (1. + delta, grad, grad))
    assert ok and checks["loss"]["max_abs_error"] == delta


def test_selector_ignores_oom_and_over_budget_trials():
    entries = [dict(status="out_of_memory", eligible=False),
               dict(status="ok", eligible=False, median_ms=0.1)]
    assert loss_benchmark._select(entries) is None
    entries.append(dict(status="ok", eligible=True, median_ms=10, peak_bytes=100,
                        tile=[1, 2], method="tiled"))
    assert loss_benchmark._select(entries)["tile"] == [1, 2]


def test_cli_report_and_no_overwrite(tmp_path, monkeypatch, capsys):
    path = tmp_path / "loss.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "loss", "--tokens", "5", "--width", "3",
                                     "--vocab", "7", "--repeats", "1", "--tile", "3x4",
                                     "--output", str(path)])
    assert bench.main() == 0
    assert json.loads(capsys.readouterr().out) == json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        bench.main()


@pytest.mark.parametrize("options", [dict(width=0), dict(warmup=-1), dict(budget_mib=1),
                                     dict(device="cuda", budget_mib=float("nan"))])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        LossBenchmarkConfig(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA peak statistics")
def test_cuda_peaks_and_budget_decisions():
    # A fresh CUDA process can allocate a persistent cuBLAS workspace on
    # its first matrix multiply. Compare the same steady-state budget
    # regardless of whether a preceding test has already warmed up cuBLAS.
    from dataclasses import replace

    settings = replace(_tiny(device="cuda", budget_mib=8), warmup=1)
    result = benchmark_loss(settings, [(4, 5)])
    assert all(r["peak_bytes"] > 0 and r["eligible"] for r in result["results"])
    impossible = benchmark_loss(_tiny(device="cuda", budget_mib=1e-6), [(4, 5)])
    assert impossible["recommendation"] is None
    assert all(r["status"] == "skipped" for r in impossible["results"])
