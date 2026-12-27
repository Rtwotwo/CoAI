"""Exercise real Llama 4 dispatch, correctness gates and the installed CLI contract.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
"""

import json
import sys
from collections import Counter

import pytest
import torch

import coai.kernels as kernels
from coai.harness import bench as cli
from coai.harness import expert_decode as bench


_SMALL = dict(dim=17, intermediate_size=23, experts=3, tokens=(1, 8, 9), warmup=0, repeats=1)


def test_cpu_oracle_fixed_inputs_and_rng():
    before = torch.get_rng_state()
    report = bench.benchmark_expert_decode(**_SMALL)
    again = bench.benchmark_expert_decode(**_SMALL)
    assert torch.equal(torch.get_rng_state(), before)
    assert report["schema"] == "coai.expert_decode.v1"
    assert report["scope"] == "Llama4TextMoe.forward" and report["shared_expert"]
    assert report["top_k"] == 1 and report["streams"] == 1
    assert report["memory"]["weight_bytes"] == 4 * 17 * (3 * 23 * 4 + 3)
    assert report["memory"]["estimated_peak_bytes"] <= report["memory"]["limit_bytes"]
    assert [r["tokens"] for r in report["measurements"]] == [1, 8, 9]
    for row, other in zip(report["measurements"], again["measurements"], strict=True):
        assert row["shape"] == [row["tokens"], 1, 17]
        assert row["expert_counts"] == other["expert_counts"]
        assert sum(row["expert_counts"][0]) == row["total_tokens"] == row["tokens"]
        assert row["cpu_oracle_max_abs_error"] < 1e-5
        assert row["max_abs_error"] == row["max_logit_error"] == 0
        assert row["speedup"] is None and row["fallback_reason"] == "cpu"
        assert set(row["timings"]) == {"eager", "cuda"}
        for timing in row["timings"].values():
            assert timing["effective_backend"] == "eager"
            assert timing["incremental_peak_bytes"] is None
            assert timing["milliseconds"] == [timing["median_ms"]]


def test_one_layer_paired_order_and_no_timed_hooks(monkeypatch):
    forward = bench.Llama4TextMoe.forward
    calls = []

    def observe(self, states):
        assert not self.training and not torch.is_grad_enabled()
        calls.append((self.expert_backend, self.router.weight.data_ptr(), states.data_ptr(),
                      bool(self.experts._forward_hooks)))
        return forward(self, states)

    monkeypatch.setattr(bench.Llama4TextMoe, "forward", observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bench.benchmark_expert_decode(tokens=(2,), dim=16, intermediate_size=8, warmup=1, repeats=3)
    order, weights, inputs, hooks = zip(*calls)
    assert len(set(weights)) == len(set(inputs)) == 1
    assert hooks == (True, True) + (False,) * 8
    assert order[-6:] == ("eager", "cuda", "cuda", "eager", "eager", "cuda")


@pytest.mark.parametrize("fault, message", [
    ("nan", "MoE output"), ("wrong", "MoE output"), ("logits", "Router logits"), ("both", "CPU oracle"),
])
def test_errors_stop_before_timing(monkeypatch, fault, message):
    forward = bench.Llama4TextMoe.forward

    def corrupt(self, states):
        out, logits = forward(self, states)
        if fault == "both" or self.expert_backend == "cuda":
            if fault == "logits":
                logits[0, 0] += 0.001
            else:
                out[0, 0, 0] += float("nan") if fault == "nan" else 1
        return out, logits

    monkeypatch.setattr(bench.Llama4TextMoe, "forward", corrupt)
    monkeypatch.setattr(bench, "perf_counter", lambda: pytest.fail("Timed an unchecked result"))
    with pytest.raises(RuntimeError, match=message):
        bench.benchmark_expert_decode(**_SMALL)


@pytest.mark.parametrize("options", [
    dict(tokens=()), dict(tokens=(1, 0)), dict(tokens=(2, 2)), dict(dim=True), dict(intermediate_size=-1),
    dict(experts=0), dict(warmup=-1), dict(repeats=0), dict(max_mib=0), dict(seed=-1), dict(seed=2**63),
    dict(streams=0), dict(streams=2), dict(dtype="float16"), dict(dtype="int8"), dict(device="meta"),
    dict(device="bad-device"), dict(expert_max_rows=0), dict(expert_max_rows=True),
    dict(atol=float("nan")), dict(rtol=float("inf")), dict(atol=-0.1), dict(tokens=(2**31,)),
])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        bench.benchmark_expert_decode(**options)


@pytest.mark.parametrize("options", [
    dict(dim=5120, intermediate_size=8192, experts=128, device="cuda", dtype="float16"),
    dict(dim=5120, intermediate_size=8192, experts=16),
    dict(dim=16, intermediate_size=32, experts=4, tokens=(1, 50000), max_mib=1),
    dict(dim=16, intermediate_size=32, experts=4, streams=4, tokens=(100,), max_mib=1, device="cuda"),
])
def test_tensor_cap_precedes_model_inputs_and_cuda(monkeypatch, options):
    def forbidden(*args, **kwargs):
        pytest.fail("Allocated before checking the requested budget")

    monkeypatch.setattr(bench, "Llama4TextMoe", forbidden)
    monkeypatch.setattr(torch, "randn", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    with pytest.raises(ValueError, match="max_mib"):
        bench.benchmark_expert_decode(**options)


def test_low_free_memory_precedes_cuda_allocations(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (128 << 20, 6 << 30))
    monkeypatch.setattr(bench, "Llama4TextMoe", lambda *a: pytest.fail("Created the model"))
    with pytest.raises(ValueError, match="available CUDA budget"):
        bench.benchmark_expert_decode(device="cuda", dtype="float16", dim=2048, intermediate_size=4096,
                                      experts=16, streams=2)


def test_cli_strict_json_and_existing_report(tmp_path, capsys, monkeypatch):
    path = tmp_path / "expert.json"
    args = ["--tokens", "2", "9", "--dim", "16", "--intermediate-size", "19", "--experts", "3",
            "--warmup", "0", "--repeats", "1", "--max-mib", "2", "--seed", "13",
            "--atol", "0.0001", "--rtol", "0", "--output", str(path)]
    threads = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", ["coai-bench", "expert-decode", *args])
    assert cli.main() == 0
    assert torch.get_num_threads() == threads
    text = path.read_text(encoding="utf-8")
    assert capsys.readouterr().out == text
    report = json.loads(text)
    assert report["seed"] == 13 and report["atol"] == 1e-4 and report["rtol"] == 0
    assert [row["tokens"] for row in report["measurements"]] == [2, 9]
    monkeypatch.setattr(bench, "benchmark_expert_decode", lambda **kw: pytest.fail("Repeated benchmark"))
    with pytest.raises(SystemExit) as exc:
        bench.main(args)
    assert exc.value.code == 2 and path.read_text(encoding="utf-8") == text


def test_failed_run_writes_no_report(tmp_path):
    path = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--max-mib", "1", "--dim", "4096", "--output", str(path)])
    assert exc.value.code == 2 and not path.exists()


def test_output_created_during_run_is_never_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "concurrent.json"

    def competing_writer(**kwargs):
        path.write_text("keep", encoding="utf-8")
        return {}

    monkeypatch.setattr(bench, "benchmark_expert_decode", competing_writer)
    with pytest.raises(FileExistsError):
        bench.main(["--output", str(path)])
    assert path.read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required")
@pytest.mark.parametrize("streams", [1, 2])
def test_cuda_dispatch_boundary_on_each_stream(streams, monkeypatch):
    native = kernels.cuda_routed_swiglu
    calls = Counter()

    def observe(x, *args):
        calls[len(x), torch.cuda.current_stream().cuda_stream] += 1
        return native(x, *args)

    monkeypatch.setattr(kernels, "cuda_routed_swiglu", observe)
    before = torch.cuda.get_rng_state()
    with torch.autocast("cuda"):
        report = bench.benchmark_expert_decode(**_SMALL, device="cuda", dtype="float16", streams=streams)
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert {rows for rows, _ in calls} == {1, 8}
    assert len({stream for _, stream in calls}) == streams
    assert len(calls) == 2 * streams and set(calls.values()) == {2}  # audit and timed run
    for row in report["measurements"]:
        assert row["total_tokens"] == row["tokens"] * streams
        assert len(row["expert_counts"]) == streams
        assert row["timings"]["eager"]["effective_backend"] == "eager"
        assert all(stats["incremental_peak_bytes"] > 0 for stats in row["timings"].values())
        actual = row["timings"]["cuda"]["effective_backend"]
        if row["tokens"] == 9:
            assert actual == "eager" and row["fallback_reason"] == "tokens_gt_8"
            assert row["speedup"] is None
        else:
            assert actual == "cuda" and row["fallback_reason"] is None
            assert row["speedup"] > 0


def test_nondefault_native_limit_round_trip():
    from coai import Llama4Config

    legacy = Llama4Config()
    assert "expert_max_rows" not in legacy.to_dict()["text_config"]
    cfg = Llama4Config(text_config=dict(expert_backend="cuda", expert_max_rows=17))
    assert Llama4Config.from_dict(cfg.to_dict()) == cfg
    assert "expert_max_rows" not in cfg.to_transformers_dict()["text_config"]
    with pytest.raises(ValueError, match="positive"):
        Llama4Config(text_config=dict(expert_max_rows=-1))


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required")
def test_explicit_limit_changes_dispatch_not_the_scores():
    for limit in (2, 9):
        report = bench.benchmark_expert_decode(**_SMALL, device="cuda", expert_max_rows=limit)
        assert report["expert_max_rows"] == limit
        for row in report["measurements"]:
            native = row["tokens"] <= limit
            assert row["timings"]["cuda"]["effective_backend"] == ("cuda" if native else "eager")
            assert row["fallback_reason"] == (None if native else f"tokens_gt_{limit}")
            assert row["max_abs_error"] < 1e-5
