"""Guardrails for optimizer comparisons on a fixed, already populated state."""

import json
import sys

import pytest
import torch

from coai.harness import MuonBenchmarkConfig, benchmark_muon
from coai.harness import bench, muon_benchmark
from coai.optim import Muon


def _config(**settings):
    options = dict(rows=8, cols=25, warmup=0, repeats=2)
    return MuonBenchmarkConfig(**{**options, **settings})


@pytest.mark.parametrize("name", ["muon", "normuon"])
@pytest.mark.parametrize("shape,rank", [((19, 6), None), ((4, 17), 1), ((8, 8), 3)])
def test_fixed_optimizer_state_and_reference(name, shape, rank):
    before = torch.random.get_rng_state()
    config = _config(rows=shape[0], cols=shape[1], optimizer=name, rank=rank)
    report = benchmark_muon(config, [None, (2,), (), (1, 3)])
    assert torch.equal(before, torch.random.get_rng_state())
    assert report["recommendation"] is not None
    assert [item["restarts"] for item in report["results"]] == [[], [2], [], [1, 3]]
    assert report["resident_tensor_bytes"] == 4 * (3 * shape[0] * shape[1] + (name == "normuon") * shape[0])
    for row in report["results"]:
        assert row["status"] == "ok" and row["eligible"]
        assert row["peak_bytes"] is None and len(row["elapsed_ms"]) == config.repeats
        assert row["checks"]["gradient"]["passed"]
        assert row["checks"]["update"]["relative_l2"] < 2e-4
        assert ("row_square" in row["checks"]) == (name == "normuon")
    json.dumps(report, allow_nan=False)


def test_corrupted_momentum_cannot_win(monkeypatch):
    original = Muon.update

    def corrupt(parameter, gradient, state, group):
        original(parameter, gradient, state, group)
        if group["ns_backend"] == "gram":
            state["momentum"].zero_()

    monkeypatch.setattr(Muon, "update", staticmethod(corrupt))
    report = benchmark_muon(_config())
    assert report["recommendation"]["method"] == "standard"
    for row in report["results"][1:]:
        assert row["checks"]["update"]["passed"]
        assert not row["checks"]["momentum"]["passed"]
        assert not row["eligible"] and row["status"] == "mismatch"


def test_tiny_step_relative_error_and_nonfinite_handling():
    target = torch.full((5,), 1e-8)
    assert not muon_benchmark._compare(target * 0, target)["passed"]
    result = muon_benchmark._compare(target * float("nan"), target)
    assert not result["passed"] and result["nonfinite"]
    json.dumps(result, allow_nan=False)


def test_cli_schedules_and_output_safety(monkeypatch, tmp_path):
    path = tmp_path / "trial.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "muon", "--rows", "12", "--cols", "7",
                                     "--warmup", "0", "--repeats", "1", "--restarts", "none",
                                     "--restarts", "1,4", "--output", str(path)])
    assert bench.main() == 0
    data = path.read_text()
    assert json.loads(data)["results"][-1]["restarts"] == [1, 4]
    with pytest.raises(SystemExit):
        bench.main()
    assert path.read_text() == data


def test_invalid_trials():
    for bad in (dict(rows=0), dict(rank=9), dict(optimizer="adam"), dict(budget_mib=3), dict(steps=0)):
        with pytest.raises(ValueError):
            _config(**bad)
    with pytest.raises(ValueError):
        benchmark_muon(_config(), [(2, 2)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA budget needs the allocation counter")
def test_budget_does_not_override_correctness():
    report = benchmark_muon(_config(device="cuda", budget_mib=1e-6))
    assert report["recommendation"] is None
    for trial in report["results"]:
        assert trial["status"] == "ok" and not trial["eligible"]
        assert trial["peak_bytes"] > 1
