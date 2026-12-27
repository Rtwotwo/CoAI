"""Exercise serial and batched shared prompt admission on the CPU paged backend."""

import json
from statistics import median

import pytest
import torch

from coai.harness import shared_prefill as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"seed": True}, {"seed": 2**64},
    {"lengths": None}, {"lengths": ()}, {"lengths": (8,)}, {"lengths": (0, 4)}, {"lengths": (True, 8)},
    {"lengths": (4097, 8)}, {"lengths": (4, 2.5)}, {"steps": 0}, {"steps": 1}, {"steps": False},
    {"page_size": 0}, {"page_size": 1.5}, {"page_size": 2**30}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_shared_prefill(**options)


def test_paired_replays_and_clock_boundaries(monkeypatch):
    runs, boundaries = [], []

    class ObservedBatcher(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert kwargs["share_prefix_pages"] is True
            runs.append((kwargs["batch_shared_prefill"], [], [], []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append((request_id, row, kwargs))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            events = super().step()
            runs[-1][2].append({e.request_id: e.index for e in events})
            return events

        def cancel(self, request_id):
            _, prompts, batches, cancellations = runs[-1]
            cancellations.append((request_id, len(prompts), len(batches)))
            return super().cancel(request_id)

    def clock():
        _, prompts, batches, _ = runs[-1]
        boundaries.append((len(runs), len(prompts), len(batches)))
        return len(runs) + (len(prompts) + len(batches)) / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", ObservedBatcher)
    monkeypatch.setattr(harness, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_shared_prefill(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.shared_prefill.v1"
    assert report["family"] == "llama4" and report["dtype"] == "torch.float32"
    assert report["question_lengths"] == [32, 48, 64]
    assert report["requests"] == 4 and report["steps"] == 3
    assert report["duplicate_id"] == "3" and report["cancelled_id"] == "0"
    assert report["replacement_id"] == "late" and report["warmup"] == 1
    assert [run[0] for run in runs] == [False, True, False, True, True, False]
    assert boundaries == [(i, n, t) for i in range(3, 7) for n, t in [(0, 0), (4, 1), (5, 5)]]
    assert max(report["max_logprob_error"].values()) < 3e-5
    for _, prompts, batches, cancellations in runs:
        assert [name for name, _, _ in prompts] == ["0", "1", "2", "3", "late"]
        assert len({row[0].data_ptr() for _, row, _ in prompts}) == 5
        assert len({id(row[1]) for _, row, _ in prompts}) == 5
        for i, (_, (image, question), options) in enumerate(prompts):
            original = runs[0][1][i if i < 3 else 0][1]
            assert torch.equal(image, original[0]) and question == original[1]
            if i < 3:
                assert len(question) == report["question_lengths"][i]
                assert all(not torch.equal(image, row[0]) for _, row, _ in prompts[:i])
            assert options == {"namespace": "bench", "max_new_tokens": 4, "stop_token_ids": ()}
        assert cancellations == [("0", 4, 1)]
        assert batches[0] == {"0": 0, "1": 0, "2": 0, "3": 0}
        assert batches[1:4] == [{"1": i, "2": i, "3": i, "late": i - 1} for i in range(1, 4)]
        assert batches[-1] == {"late": 3}

    policies = report["measurements"]
    assert set(policies) == {"serial", "batched"}
    reference = policies["serial"]["samples"][0]["requests"]
    widths = report["prompt_lengths"]
    for name, summary in policies.items():
        assert summary["decode_backend"] == "paged" and summary["share_prefix_pages"] is True
        assert summary["batch_shared_prefill"] is (name == "batched")
        samples = summary["samples"]
        assert len(samples) == 2
        assert summary["median_first_step_ms"] == median(s["first_step_ms"] for s in samples)
        assert summary["median_elapsed_ms"] == median(s["elapsed_ms"] for s in samples)
        for sample in samples:
            assert sample["first_step_ms"] == pytest.approx(5.)
            assert sample["elapsed_ms"] == pytest.approx(10.)
            assert sample["completed"] == 4 and sample["cancelled"] == 1
            assert sample["generated_tokens"] == 17
            assert set(sample["requests"]) == {"0", "1", "2", "3", "late"}
            for key, row in sample["requests"].items():
                size = 1 if key == "0" else 4
                replay = key in ("3", "late")
                expected = reference["3" if replay or key == "0" else key]
                assert row["prompt_tokens"] == widths[0 if replay else int(key)]
                assert row["matched_tokens"] == [widths[0] if replay else 0] * size
                assert row["tokens"] == expected["tokens"][:size]
                assert row["logprobs"] == pytest.approx(expected["logprobs"][:size], abs=3e-5, rel=3e-5)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_cold_calls_padding_and_live_pages(family):
    report = harness.benchmark_shared_prefill(family, lengths=(8, 37), steps=2, repeats=1)
    widths = report["prompt_lengths"]
    initial = [*widths, widths[0]]
    padded = 3 * max(widths)
    logical = sum((w + 2 + 15) // 16 for w in initial)
    unit = report["bytes_per_token"]
    limits = report["limits"]
    assert limits["max_active"] == limits["max_waiting"] == 3
    assert limits["max_prefill_tokens"] == padded
    assert limits["max_decode_tokens"] == padded + 6
    assert limits["max_kv_bytes"] >= max(logical * 16, padded) * unit
    assert limits["resident_bytes"] == 0
    for name, summary in report["measurements"].items():
        batched = name == "batched"
        sample, = summary["samples"]
        first, end = sample["first_pages"], sample["end_pages"]
        work = 2 * max(widths) if batched else sum(widths)
        assert sample["first_prefill_tokens"] == work
        assert sample["late_prefill_tokens"] == 0
        assert sample["pool_bytes"] == limits["max_kv_bytes"]
        assert sample["resident_bytes"] == 0
        assert first["logical_pages"] == logical
        assert first["borrowed_pages"] == widths[0] // 16
        assert first["active_pages"] == logical - first["borrowed_pages"]
        assert sample["active_kv_bytes"] == first["active_pages"] * 16 * unit
        assert sample["used_kv_bytes"] == (sum(initial) - first["borrowed_pages"] * 16) * unit
        assert first["full_hits"] == 1 and end["full_hits"] == 2
        for snapshot in (first, end):
            assert snapshot["cold_forwards"] == (1 if batched else 2)
            assert snapshot["cold_batches"] == int(batched)
            assert snapshot["batched_rows"] == (2 if batched else 0)
            assert snapshot["padding_columns"] == work - sum(widths)
        assert end["active_pages"] == end["borrowed_pages"] == end["idle_pages"] == 0


@pytest.mark.parametrize("lengths, page_size", [((8, 13, 18), 1), ((8, 8), 128), ((13, 1024), 16)])
def test_small_pages_equal_questions_and_long_context(lengths, page_size):
    report = harness.benchmark_shared_prefill(lengths=lengths, steps=2, page_size=page_size, repeats=1)
    widths = report["prompt_lengths"]
    assert report["max_position_embeddings"] >= max(widths) + 2 > max(lengths)
    for summary in report["measurements"].values():
        sample, = summary["samples"]
        pages = sample["first_pages"]
        assert sample["requests"]["late"]["matched_tokens"] == [widths[0]] * 3
        assert sample["late_prefill_tokens"] == 0
        if page_size == 1:
            assert pages["partial_hits"] > 0
            assert sample["first_prefill_tokens"] == sum(widths) - pages["restored_columns"] + pages["padding_columns"]
        elif page_size == 128:
            assert pages["borrowed_pages"] == 0 and pages["full_hits"] == 1
        else:
            assert sample["pool_bytes"] >= 3 * max(widths) * report["bytes_per_token"]


@pytest.mark.parametrize("batched, measure, name, field", [
    (True, False, "0", "tokens"), (True, True, "late", "logprobs"), (False, True, "1", "tokens"),
])
def test_drift_fails_during_warmup_or_measurement(monkeypatch, batched, measure, name, field):
    trace = harness._trace

    def corrupt(*args, **kwargs):
        sample = trace(*args, **kwargs)
        if kwargs["batched"] == batched and kwargs["measure"] == measure:
            sample["requests"][name][field][-1] += 1
        return sample

    monkeypatch.setattr(harness, "_trace", corrupt)
    with pytest.raises(AssertionError, match=f"request {name}"):
        harness.benchmark_shared_prefill("qwen3_vl", lengths=(8, 13), steps=2, repeats=1)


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
    with pytest.raises(SystemExit) as error:
        harness.main(["--steps", "1"])
    assert error.value.code == 2
    assert torch.get_num_threads() == threads
