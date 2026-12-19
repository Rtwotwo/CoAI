"""Correctness gates for the router experiment and shared training timer."""

import json
import sys

import pytest
import torch

from coai.harness import RouterBenchmarkConfig, benchmark_router
from coai.harness import bench, router_benchmark


def _tiny(**kwargs):
    return RouterBenchmarkConfig(layers=3, tokens=13, experts=7, top_k=3, repeats=2, warmup=1, **kwargs)


def test_joint_loss_and_gradients_with_padding():
    state = torch.random.get_rng_state()
    report = benchmark_router(_tiny(padding=5), [1, 4, 15, 13])
    assert torch.equal(state, torch.random.get_rng_state())
    assert report["valid_layer_rows"] == 24
    assert report["dense_one_hot_bytes"] == 8 * 24 * 3 * 7
    assert report["score_bytes"] == 4 * 3 * 13 * 7
    assert [item["tile"] for item in report["results"]] == [None, None, None, 1, 4, 13]
    for item in report["results"]:
        assert item["status"] == "ok" and item["eligible"]
        assert item["peak_bytes"] is None and len(item["elapsed_ms"]) == 2
        assert item["checks"]["worst_grad_error_over_limit"] <= 1
    assert report["recommendation"]["median_ms"] == min(r["median_ms"] for r in report["results"])
    json.dumps(report, allow_nan=False)


def test_wrong_gradient_disqualifies_recompute(monkeypatch):
    real = router_benchmark.router_load_balancing_loss

    def broken(*args, **kwargs):
        loss = real(*args, **kwargs)
        return loss.detach() + (loss - loss.detach()) * 2

    monkeypatch.setattr(router_benchmark, "router_load_balancing_loss", broken)
    result = benchmark_router(_tiny(), [3])
    trial = result["results"][-1]
    assert trial["status"] == "mismatch" and not trial["eligible"]
    assert trial["checks"]["loss_abs_error"] < trial["checks"]["loss_limit"]
    assert trial["checks"]["worst_grad_error_over_limit"] > 1
    assert result["recommendation"]["method"] != "recompute"


def test_cli_never_allocates_excluded_one_hot_or_overwrites(tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The one-hot allocation exceeds the requested limit")

    monkeypatch.setattr(router_benchmark, "_dense", forbidden)
    output = tmp_path / "router.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "router", "--layers", "2", "--tokens", "7", "--experts", "5",
        "--top-k", "2", "--tile", "3", "--dense-limit-mib", "0", "--repeats", "1",
        "--output", str(output),
    ])
    assert bench.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["results"][0]["status"] == "skipped"
    with pytest.raises(SystemExit):
        bench.main()


@pytest.mark.parametrize("options", [
    dict(top_k=65), dict(layers=0), dict(tokens=1, padding=1), dict(experts=0),
    dict(warmup=-1), dict(repeats=0), dict(budget_mib=12), dict(dense_limit_mib=float("nan")),
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        RouterBenchmarkConfig(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory measurement")
def test_gpu_peaks_reject_all_over_budget():
    report = benchmark_router(_tiny(device="cuda", budget_mib=1e-6), [4])
    assert report["recommendation"] is None
    for item in report["results"]:
        assert item["peak_bytes"] > 0 and item["status"] == "ok"
        assert not item["eligible"]
