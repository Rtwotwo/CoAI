"""Fixed-weight regression for recurrent training with activation recomputation."""

import pytest
import torch

from coai.harness.lm.loop_training import benchmark_loop_training
from coai.harness.ops.loss_benchmark import LossBenchmarkConfig


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_all_projection_and_checkpoint_policies(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA required")
    cfg = LossBenchmarkConfig(tokens=13, width=24, vocab=37, warmup=1, repeats=1, device=device)
    before = torch.random.get_rng_state()
    result = benchmark_loop_training(cfg, depths=(2,), token_chunk_size=7, vocab_chunk_size=17)
    assert torch.equal(before, torch.random.get_rng_state())
    rows = result["results"]
    assert len(rows) == (12 if device == "cuda" else 8)
    assert {row["model"] for row in rows} == {"huginn_raven", "ouro"}
    assert {row["checkpoint"] for row in rows} == {True, False}
    for row in rows:
        assert row["status"] == "ok" and row["eligible"] and row["checks"]["parameter_tensors"] > 0
        assert row["checks"]["max_gradient_error"] < 5e-6
        assert (row["peak_bytes"] is None) == (device == "cpu")
        assert row["median_ms"] > 0


@pytest.mark.parametrize("invalid", [dict(depths=()), dict(depths=(True,)), dict(families=("unknown",)),
                                      dict(token_chunk_size=0)])
def test_invalid_training_experiment(invalid):
    with pytest.raises(ValueError):
        benchmark_loop_training(LossBenchmarkConfig(), **invalid)
