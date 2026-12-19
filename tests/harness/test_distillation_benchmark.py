"""Verify the distillation CLI, numerical gates and allocation policy."""

import json
import sys

import pytest
import torch

from coai.harness import DistillationBenchmarkConfig, benchmark_distillation
from coai.harness import bench, distillation_benchmark


def _config(**options):
    return DistillationBenchmarkConfig(
        tokens=7, vocab=19, width=5, teacher_width=11, warmup=1, repeats=2, **options,
    )


@pytest.mark.parametrize("method", ["jsd", "forward_kl", "reverse_kl"])
def test_native_oracle_and_both_gradient_checks(method):
    rng = torch.get_rng_state()
    cfg = _config(method=method, temperature=0.8, teacher_weight=0.23)
    report = benchmark_distillation(cfg, [(4, 5), (7, 19), (9, 20)])
    assert torch.equal(torch.get_rng_state(), rng)
    assert report["dense_pair_bytes"] == 8 * 7 * 19
    assert report["student_weight_gradient_bytes"] == 4 * 5 * 19
    assert [r["tile"] for r in report["results"]] == [None, [4, 5], [7, 19]]
    for trial in report["results"]:
        assert trial["status"] == "ok" and trial["eligible"]
        assert len(trial["elapsed_ms"]) == 2 and trial["peak_bytes"] is None
        assert set(trial["checks"]) == {"loss", "features_grad", "weight_grad"}
    assert report["recommendation"]["median_ms"] == min(row["median_ms"] for row in report["results"])
    json.dumps(report, allow_nan=False)


def test_no_recommendation_for_correct_loss_with_missing_head_gradient(monkeypatch):
    real = distillation_benchmark.linear_distillation_loss

    def frozen(x, head, *args, **kwargs):
        import copy
        return real(x, copy.deepcopy(head).requires_grad_(False), *args, **kwargs)

    monkeypatch.setattr(distillation_benchmark, "linear_distillation_loss", frozen)
    report = benchmark_distillation(_config(), [(2, 3)])
    row = report["results"][1]
    assert row["status"] == "mismatch" and row["checks"]["missing_gradient"]
    assert report["recommendation"]["method"] == "dense"


def test_report_cli_round_trip_and_overwrite_protection(tmp_path, capsys, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "distill", "--tokens", "5", "--width", "7", "--teacher-width", "4",
        "--vocab", "13", "--tile", "3x5", "--warmup", "0", "--repeats", "1",
        "--output", str(path),
    ])
    assert bench.main() == 0
    assert json.loads(capsys.readouterr().out) == json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        bench.main()


@pytest.mark.parametrize("options", [
    dict(method="sampled"), dict(teacher_width=0), dict(temperature=0),
    dict(teacher_weight=1), dict(budget_mib=float("inf"), device="cuda"),
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        DistillationBenchmarkConfig(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA measurement required")
def test_cuda_shortlist_distinguishes_lower_bound_and_measured_peak():
    cfg = _config(device="cuda", budget_mib=0.0005)
    result = benchmark_distillation(cfg, [(2, 3)])
    dense, tiled = result["results"]
    assert dense["status"] == "skipped"
    assert tiled["status"] == "ok" and tiled["peak_bytes"] > cfg.budget_bytes
    assert result["recommendation"] is None
