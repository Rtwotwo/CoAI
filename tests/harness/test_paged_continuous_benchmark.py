"""Exercise real packed and paged image-to-text replays on CPU."""

import json
from statistics import median

import pytest
import torch

from coai.harness import paged_continuous as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"seed": True},
    {"lengths": ()}, {"lengths": (1,)}, {"lengths": (0, 4)}, {"lengths": (True, 8)},
    {"lengths": (4097, 8)}, {"steps": 0}, {"steps": False}, {"page_size": 0},
    {"page_size": 1.5}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_paged_continuous(**options)


def test_paired_replays_preserve_histories_and_measure_only_decode(monkeypatch):
    # The clock must bracket just the four full-batch decode steps, after both warmups.
    steps = []
    advance = harness.ContinuousBatcher.step

    def step(engine):
        events = advance(engine)
        steps.append([event.index for event in events])
        return events

    boundaries = []

    def clock():
        boundaries.append(len(steps))
        return len(steps) / 1000

    monkeypatch.setattr(harness.ContinuousBatcher, "step", step)
    monkeypatch.setattr(harness, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_paged_continuous(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.paged_continuous.v1"
    assert report["dtype"] == "torch.float32"
    assert steps == [[i] * 3 for i in range(5)] * 6
    assert boundaries == [11, 15, 16, 20, 21, 25, 26, 30]
    assert max(report["max_logprob_error"].values()) < 3e-5

    widths = report["prompt_lengths"]
    unit = report["bytes_per_token"]
    packed = sum(w + 4 for w in widths) * unit
    paged = sum((w + 4 + 15) // 16 for w in widths) * 16 * unit
    assert report["limits"]["max_active"] == 3
    assert report["limits"]["max_kv_bytes"] == paged > packed
    policies = report["measurements"]
    assert set(policies) == {"packed", "paged"}
    reference = policies["packed"]["samples"][0]["requests"]
    for name, summary in policies.items():
        assert summary["decode_backend"] == name
        assert summary["peak_incremental_bytes"] is summary["peak_total_bytes"] is None
        samples = summary["samples"]
        assert len(samples) == 2
        assert summary["median_decode_ms"] == median(s["decode_ms"] for s in samples)
        assert summary["median_step_ms"] == pytest.approx(1.)
        for sample in samples:
            assert sample["incremental_peak_bytes"] is sample["total_peak_bytes"] is None
            assert sample["live_bytes"] is None
            assert sample["generated_tokens"] == 15 and sample["decode_tokens"] == 12
            assert sample["resident_bytes"] == 0
            assert sample["used_kv_bytes"] == sum(widths) * unit
            assert sample["active_kv_bytes"] == (packed if name == "packed" else paged)
            assert sample["allocated_kv_bytes"] == sample["active_kv_bytes"]
            assert sample["pool_bytes"] == (0 if name == "packed" else paged)
            for i, width in enumerate(widths):
                row = sample["requests"][str(i)]
                expected = reference[str(i)]
                assert row["prompt_tokens"] == width > report["question_lengths"][i]
                assert len(row["tokens"]) == len(row["logprobs"]) == 5
                assert row["tokens"] == expected["tokens"]
                assert row["logprobs"] == pytest.approx(expected["logprobs"], abs=3e-5, rel=3e-5)


@pytest.mark.parametrize("family, length", [("llama4", 1024), ("llava", 512), ("llava_next", 512)])
def test_long_context_and_unassigned_pool_pages(family, length):
    report = harness.benchmark_paged_continuous(family, lengths=(13, length), steps=1, repeats=1)
    widths = report["prompt_lengths"]
    assert max(widths) > length
    assert report["max_position_embeddings"] >= max(widths) + 1
    padded = 2 * max(widths)
    unit = report["bytes_per_token"]
    limits = report["limits"]
    assert limits["max_prefill_tokens"] == padded
    assert limits["max_decode_tokens"] == padded + 2
    assert limits["max_kv_bytes"] == padded * unit
    sample, = report["measurements"]["paged"]["samples"]
    assert sample["pool_bytes"] == sample["allocated_kv_bytes"] == padded // 16 * 16 * unit
    assert sample["allocated_kv_bytes"] > sample["active_kv_bytes"] >= sample["used_kv_bytes"]


@pytest.mark.parametrize("measure, field, index", [(False, "tokens", 0), (True, "logprobs", -1)])
def test_drift_fails_during_warmup_or_measurement(monkeypatch, measure, field, index):
    trace = harness._trace

    def corrupt(*args, **kwargs):
        sample = trace(*args, **kwargs)
        if kwargs["backend"] == "paged" and kwargs["measure"] == measure:
            sample["requests"]["1"][field][index] += 1
        return sample

    monkeypatch.setattr(harness, "_trace", corrupt)
    with pytest.raises(AssertionError, match="request 1"):
        harness.benchmark_paged_continuous("qwen3_vl", lengths=(8, 13), steps=2, repeats=1)


def test_cli_writes_exclusively_and_restores_threads(tmp_path, capsys):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--lengths", "8", "18", "--steps", "2",
            "--page-size", "7", "--repeats", "1", "--seed", "2026", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    trace = json.loads(data)
    assert json.loads(capsys.readouterr().out) == trace
    assert trace["family"] == "qwen2_5_vl" and trace["question_lengths"] == [8, 18]
    assert trace["steps"] == 2 and trace["page_size"] == 7 and trace["seed"] == 2026
    assert trace["repeats"] == trace["threads"] == 1
    with pytest.raises(SystemExit) as error:
        harness.main(args)
    assert error.value.code == 2
    assert path.read_bytes() == data
