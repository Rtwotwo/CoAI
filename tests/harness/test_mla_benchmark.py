"""Validate the streamed oracle, performance report and allocation policy."""

import json
import sys

import pytest
import torch

from coai.harness import MLABenchmarkConfig, benchmark_mla
from coai.harness import bench, mla_benchmark


def _config(**overrides):
    values = dict(length=131, suffix=3, batch=2, warmup=0, repeats=2)
    return MLABenchmarkConfig(**(values | overrides))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_bytes_and_finite_measurements(backend):
    original = torch.random.get_rng_state()
    report = benchmark_mla(_config(backend=backend))
    assert torch.equal(original, torch.random.get_rng_state())
    assert report["reference"] == "expanded_fp32_online_128"
    assert report["geometry"]["num_attention_heads"] == 4
    dense, compact = report["results"]
    assert dense["method"] == "expanded" and compact["method"] == "latent"
    for row, width in ((dense, 4 * (12 + 8 + 8)), (compact, 16 + 8)):
        assert row["status"] == "ok" and row["eligible"]
        assert row["checks"]["relative_l2"] < 2e-5
        assert row["prefix_bytes"] == 2 * 131 * width * 4
        assert row["updated_cache_bytes"] == 2 * 134 * width * 4
        assert len(row["elapsed_ms"]) == 2
        assert row["peak_bytes"] is None and row["working_bytes"] is None
    assert report["recommendation"]["median_ms"] == min(r["median_ms"] for r in report["results"])
    json.dumps(report, allow_nan=False)


def test_online_reference_matches_uncached_attention_at_tile_boundaries():
    torch.manual_seed(7)
    layer, rotary = mla_benchmark._module(_config())
    states = torch.randn(2, 17, 64)
    phases = rotary(torch.arange(17)[None], torch.float32)
    standard = layer(states, phases, offset=0, prefix=None, attention_mask=None,
                     use_cache=False, output_attentions=False).states
    for tile in (1, 3, 7, 16, 32):
        actual = mla_benchmark._reference(layer, states, phases, 7, tile=tile)
        torch.testing.assert_close(actual, standard[:, 7:], atol=1e-6, rtol=1e-5)


def test_reference_mismatch_is_never_selected(monkeypatch):
    original = mla_benchmark._reference
    monkeypatch.setattr(mla_benchmark, "_reference", lambda *a: original(*a) * 2)
    report = benchmark_mla(_config())
    assert report["recommendation"] is None
    for row in report["results"]:
        assert row["status"] == "mismatch" and not row["eligible"]
    bad = mla_benchmark._check(torch.tensor([float("nan")]), torch.ones(1), "float32")
    assert not bad["passed"]
    json.dumps(bad, allow_nan=False)


def test_new_file_only(tmp_path, monkeypatch):
    output = tmp_path / "mla.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "mla", "--length", "11", "--repeats", "1",
                                     "--warmup", "0", "--output", str(output)])
    assert bench.main() == 0
    original = output.read_bytes()
    assert json.loads(original)["settings"]["length"] == 11
    with pytest.raises(SystemExit):
        bench.main()
    assert output.read_bytes() == original


def test_invalid_settings():
    for options in (dict(length=0), dict(batch=-2), dict(warmup=-1), dict(suffix=0), dict(repeats=0),
                    dict(dtype="int8"), dict(backend="flash"), dict(family="custom"), dict(budget_mib=3)):
        with pytest.raises(ValueError):
            _config(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Allocation metrics require CUDA")
def test_budget_counts_resident_prefix_and_new_allocation():
    config = _config(device="cuda", length=512, budget_mib=.5)
    dense, compact = benchmark_mla(config)["results"]
    for row in (dense, compact):
        assert row["status"] == "ok" and row["peak_bytes"] > 0
        assert row["working_bytes"] == row["prefix_bytes"] + row["peak_bytes"]
        assert row["eligible"] == (row["working_bytes"] <= config.budget_bytes)
    assert not dense["eligible"]
    assert compact["eligible"]
