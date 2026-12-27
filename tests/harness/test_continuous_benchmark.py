"""Exercise the public benchmark entry point with a real visual decoder."""

import json
import sys

import pytest
import torch

from coai.harness import benchmark_continuous
from coai.harness import bench


def test_prefill_imports_survive_shared_processor_move():
    from coai.generation import prefill_inputs
    from coai.harness import prefill, prefill_inputs as legacy

    assert prefill.PREFILL_FAMILIES is legacy.PREFILL_FAMILIES is prefill_inputs.PREFILL_FAMILIES
    assert prefill.DENSE_FAMILIES is prefill_inputs.DENSE_FAMILIES
    assert legacy.encode_prompts is prefill_inputs.encode_prompts
    assert legacy.collate_prompts is prefill_inputs.collate_prompts
    assert prefill.kv_bytes_per_token is prefill_inputs.kv_bytes_per_token


@pytest.mark.parametrize("options", [
    {"repeats": True}, {"repeats": 0}, {"family": "unknown"}, {"device": "meta"},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        benchmark_continuous(**options)


def test_trace_cli_is_reproducible_and_does_not_clobber(monkeypatch, capsys, tmp_path):
    path = tmp_path / "measurements.json"
    args = ["coai-bench", "continuous", "--family", "llama4", "--repeats", "1", "--output", str(path)]
    monkeypatch.setattr(sys, "argv", args)
    threads = torch.get_num_threads()
    state = torch.get_rng_state()
    assert bench.main() == 0
    assert torch.get_num_threads() == threads
    assert torch.equal(state, torch.get_rng_state())
    data = path.read_bytes()
    trace = json.loads(data)
    assert json.loads(capsys.readouterr().out) == trace
    assert trace["schema"] == "coai.continuous.v1"
    assert trace["delivered_tokens"] == 25
    assert max(trace["max_logprob_error"].values()) < 3e-5
    for policy, summary in trace["measurements"].items():
        assert summary["peak_incremental_bytes"] is None
        sample, = summary["samples"]
        assert sample["decode_calls"] == (19 if policy == "isolated" else 10)
        assert sample["requests"]["foreign"]["matched_tokens"] == 0
        assert (sample["requests"]["again"]["matched_tokens"] > 0) == (policy == "resident")
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
    assert path.read_bytes() == data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trace_records_real_device_allocations():
    record = benchmark_continuous("qwen2_5_vl", device="cuda", repeats=1)
    assert record["gpu"] and record["device"] == "cuda"
    assert all(row["peak_incremental_bytes"] > 0 for row in record["measurements"].values())
