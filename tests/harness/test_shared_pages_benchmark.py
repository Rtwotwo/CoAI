"""Exercise paired repeat-prompt replays on the CPU paged backend."""

import json
from statistics import median

import pytest
import torch

from coai.harness import shared_pages as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"length": True}, {"requests": 1}, {"requests": 2.5},
    {"steps": 0}, {"steps": 1}, {"steps": False}, {"page_size": 0}, {"page_size": 1.5}, {"page_size": 2**30},
    {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_shared_pages(**options)


def test_paired_replays_and_clock_boundaries(monkeypatch):
    runs, boundaries = [], []

    class ObservedBatcher(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            runs.append((kwargs["share_prefix_pages"], [], [], []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append((request_id, row, kwargs))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            events = super().step()
            runs[-1][2].append({event.request_id: event.index for event in events})
            return events

        def page_info(self):
            runs[-1][3].append(len(runs[-1][2]))
            return super().page_info()

    def clock():
        _, prompts, batches, _ = runs[-1]
        boundaries.append((len(runs), len(prompts), len(batches)))
        return len(runs) + (len(prompts) + len(batches)) / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", ObservedBatcher)
    monkeypatch.setattr(harness, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_shared_pages(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.shared_pages.v1"
    assert report["dtype"] == "torch.float32"
    assert report["requests"] == 4 and report["steps"] == 4
    assert report["cancelled_id"] == "3" and report["replacement_id"] == "late"
    assert [run[0] for run in runs] == [False, True, False, True, True, False]
    assert boundaries == [(i, n, t) for i in range(3, 7) for n, t in [(0, 0), (4, 1), (5, 6)]]
    assert max(report["max_logprob_error"].values()) < 3e-5
    image, question = runs[0][1][0][1]
    for shared, prompts, batches, snapshots in runs:
        assert snapshots == ([1, 6] if shared else [])
        assert [name for name, _, _ in prompts] == ["0", "1", "2", "3", "late"]
        assert len({row[0].data_ptr() for _, row, _ in prompts}) == 5
        assert len({id(row[1]) for _, row, _ in prompts}) == 5
        for _, row, options in prompts:
            assert torch.equal(row[0], image) and row[1] == question
            assert options == {"namespace": "bench", "max_new_tokens": 5, "stop_token_ids": ()}
        assert batches[0] == {"0": 0, "1": 0, "2": 0, "3": 0}
        assert batches[1:5] == [{"0": i, "1": i, "2": i, "late": i - 1} for i in range(1, 5)]
        assert batches[-1] == {"late": 4}

    width = report["prompt_tokens"]
    assert width > report["question_length"] == len(question) == 64
    limits = report["limits"]
    assert limits["max_active"] == limits["max_waiting"] == 4
    assert limits["max_prefill_tokens"] == 4 * width
    assert limits["max_decode_tokens"] == 4 * (width + 4)
    assert limits["resident_bytes"] == 0
    page_bytes = 16 * report["bytes_per_token"]
    logical = 4 * ((width + 4 + 15) // 16)
    assert limits["max_kv_bytes"] == logical * page_bytes
    policies = report["measurements"]
    assert set(policies) == {"private", "shared"}
    reference = policies["private"]["samples"][0]["requests"]["0"]
    for name, summary in policies.items():
        shared = name == "shared"
        assert summary["decode_backend"] == "paged"
        assert summary["share_prefix_pages"] is shared
        samples = summary["samples"]
        assert len(samples) == 2
        assert summary["median_first_step_ms"] == median(s["first_step_ms"] for s in samples)
        assert summary["median_elapsed_ms"] == median(s["elapsed_ms"] for s in samples)
        for sample in samples:
            assert sample["first_step_ms"] == pytest.approx(5.)
            assert sample["elapsed_ms"] == pytest.approx(11.)
            assert sample["pool_bytes"] == limits["max_kv_bytes"]
            assert sample["resident_bytes"] == 0
            borrowed = 3 * (width // 16) if shared else 0
            assert sample["active_kv_bytes"] == (logical - borrowed) * page_bytes
            if shared:
                first, end = sample["first_pages"], sample["end_pages"]
                assert first["logical_pages"] == logical
                assert first["active_pages"] == logical - borrowed
                assert first["borrowed_pages"] == borrowed > 0
                assert first["cold_forwards"] == end["cold_forwards"] == 1
                assert first["full_hits"] == 3 and end["full_hits"] == 4
                assert end["active_pages"] == end["borrowed_pages"] == 0
                assert {"idle_pages", "copied_columns", "evictions"} <= end.keys()
            else:
                assert "first_pages" not in sample and "end_pages" not in sample
            assert sample["completed"] == 4 and sample["cancelled"] == 1
            assert sample["generated_tokens"] == 21
            assert set(sample["requests"]) == {"0", "1", "2", "3", "late"}
            for key, row in sample["requests"].items():
                size = 1 if key == "3" else 5
                assert row["prompt_tokens"] == width
                assert row["matched_tokens"] == [width if shared and key != "0" else 0] * size
                assert row["tokens"] == reference["tokens"][:size]
                assert row["logprobs"] == pytest.approx(reference["logprobs"][:size], abs=3e-5, rel=3e-5)


@pytest.mark.parametrize("length, page_size", [(1024, 16), (8, 128)])
def test_long_context_and_subpage_prompt(length, page_size):
    report = harness.benchmark_shared_pages(length=length, requests=2, steps=2, page_size=page_size, repeats=1)
    width = report["prompt_tokens"]
    assert report["max_position_embeddings"] >= width + 2 > length
    private, = report["measurements"]["private"]["samples"]
    shared, = report["measurements"]["shared"]["samples"]
    assert private["pool_bytes"] == shared["pool_bytes"] == report["limits"]["max_kv_bytes"]
    assert private["pool_bytes"] >= 2 * width * report["bytes_per_token"]
    saved = (width // page_size) * page_size * report["bytes_per_token"]
    assert private["active_kv_bytes"] - shared["active_kv_bytes"] == saved
    assert shared["requests"]["late"]["matched_tokens"] == [width] * 3


@pytest.mark.parametrize("measure, name, field", [(False, "1", "tokens"), (True, "late", "logprobs")])
def test_drift_fails_for_interrupted_and_replacement_events(monkeypatch, measure, name, field):
    trace = harness._trace

    def corrupt(*args, **kwargs):
        sample = trace(*args, **kwargs)
        if kwargs["shared"] and kwargs["measure"] == measure:
            sample["requests"][name][field][-1] += 1
        return sample

    monkeypatch.setattr(harness, "_trace", corrupt)
    with pytest.raises(AssertionError, match=f"request {name}"):
        harness.benchmark_shared_pages("qwen3_vl", length=8, requests=2, steps=2, page_size=7, repeats=1)


def test_cli_writes_exclusively_and_restores_threads(tmp_path, capsys):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--length", "8", "--requests", "3",
            "--steps", "2", "--page-size", "7", "--repeats", "1", "--seed", "2026", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    trace = json.loads(data)
    assert json.loads(capsys.readouterr().out) == trace
    assert trace["family"] == "qwen2_5_vl" and trace["question_length"] == 8
    assert trace["requests"] == 3 and trace["steps"] == 2 and trace["page_size"] == 7
    assert trace["seed"] == 2026 and trace["repeats"] == trace["threads"] == 1
    with pytest.raises(SystemExit) as error:
        harness.main(args)
    assert error.value.code == 2
    assert path.read_bytes() == data
