"""Exercise paged replay of edited visual questions on the CPU backend."""

import json
from statistics import median
from types import SimpleNamespace

import pytest
import torch

from coai.harness import paged_suffix as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"length": True}, {"length": 1.5}, {"suffix": 0}, {"suffix": False},
    {"length": 16, "suffix": 17}, {"suffix": 2.5}, {"images": True}, {"images": 0}, {"images": 3},
    {"images": 1.0}, {"steps": 0}, {"steps": False}, {"page_size": 0}, {"page_size": 1.5},
    {"page_size": 2**30}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_paged_suffix(**options)


@pytest.mark.parametrize("images, page_size", [(1, 128), (2, 16)])
def test_rejects_a_miss_or_a_match_before_the_last_image(images, page_size):
    with pytest.raises(ValueError, match="longer unchanged prefix"):
        harness.benchmark_paged_suffix(length=16, suffix=8, images=images, page_size=page_size, repeats=1)


def test_both_peaks_use_one_primed_baseline(monkeypatch):
    """Simulate allocator readings on CPU without initializing a GPU runtime."""
    calls = []
    device = SimpleNamespace(type="cuda")
    peaks = iter([11264, 14336])
    times = iter([1., 1.25, 1.75])

    def record(name, target):
        assert target is device
        calls.append(name)

    counters = SimpleNamespace(
        synchronize=lambda d: record("sync", d),
        memory_allocated=lambda d: record("baseline", d) or 10240,
        reset_peak_memory_stats=lambda d: record("reset", d),
        max_memory_allocated=lambda d: record("peak", d) or next(peaks),
    )
    monkeypatch.setattr(harness, "torch", SimpleNamespace(cuda=counters))
    monkeypatch.setattr(harness, "perf_counter", lambda: next(times))
    assert harness._start(device, measure=False) == (None, None)
    start, baseline = harness._start(device, measure=True)
    assert baseline == 10240
    assert harness._reading(device, start, baseline) == (250., 1024)
    assert harness._reading(device, start, baseline) == (750., 4096)
    assert calls == ["sync", "baseline", "reset", "sync", "peak", "sync", "peak"]


def test_paired_replays_and_clock_boundaries(monkeypatch):
    runs, boundaries = [], []

    class ObservedBatcher(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert kwargs["share_prefix_pages"] is True and kwargs["decode_backend"] == "paged"
            runs.append((kwargs["direct_suffix"], [], [], []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append((request_id, row, kwargs))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            events = super().step()
            runs[-1][2].append({event.request_id: event.index for event in events})
            return events

        def cancel(self, request_id):
            _, prompts, batches, cancellations = runs[-1]
            cancellations.append((request_id, len(prompts), len(batches)))
            return super().cancel(request_id)

    def clock():
        _, prompts, batches, cancellations = runs[-1]
        counts = len(prompts), len(batches), len(cancellations)
        boundaries.append((len(runs), *counts))
        return len(runs) + sum(counts) / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", ObservedBatcher)
    monkeypatch.setattr(harness, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_paged_suffix(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.paged_suffix.v1" and report["synthetic"] is True
    assert report["family"] == "llama4" and report["dtype"] == "torch.float32"
    assert report["question_length"] == 256 and report["suffix"] == 13 and report["images"] == 1
    assert report["steps"] == 3 and report["page_size"] == 16 and report["seed"] == 314
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [run[0] for run in runs] == [False, True, False, True, True, False]
    assert boundaries == [(i, *counts) for i in range(3, 7) for counts in [(1, 1, 0), (2, 2, 0), (2, 5, 1)]]
    image, question = runs[0][1][0][1]
    assert len(question) == 256
    for _, prompts, batches, cancellations in runs:
        assert [name for name, _, _ in prompts] == ["original", "edited"]
        for name, (pixels, text), options in prompts:
            assert torch.equal(pixels, image) and text[:-13] == question[:-13]
            if name == "original":
                assert text == question
            else:
                assert text[-13:] == [50 if x != 50 else 51 for x in question[-13:]]
                assert pixels.data_ptr() != prompts[0][1][0].data_ptr() and text is not prompts[0][1][1]
            assert options == {"namespace": "bench", "max_new_tokens": 4, "stop_token_ids": ()}
        assert batches == [{"original": 0}, {"original": 1, "edited": 0},
                           {"edited": 1}, {"edited": 2}, {"edited": 3}]
        assert cancellations == [("original", 2, 2)]

    policies = report["measurements"]
    assert set(policies) == {"restored", "direct"}
    reference = policies["restored"]["samples"][0]["requests"]
    assert max(report["max_logprob_error"].values()) < 3e-5
    for name, summary in policies.items():
        assert summary["decode_backend"] == "paged" and summary["share_prefix_pages"] is True
        assert summary["direct_suffix"] is (name == "direct")
        samples = summary["samples"]
        assert len(samples) == 2
        assert summary["median_first_step_ms"] == median(s["first_step_ms"] for s in samples)
        assert summary["median_elapsed_ms"] == median(s["elapsed_ms"] for s in samples)
        assert summary["peak_first_incremental_bytes"] is summary["peak_incremental_bytes"] is None
        for sample in samples:
            assert sample["first_step_ms"] == pytest.approx(2.)
            assert sample["elapsed_ms"] == pytest.approx(6.)
            assert sample["baseline_bytes"] is None
            assert sample["first_incremental_peak_bytes"] is sample["incremental_peak_bytes"] is None
            assert sample["generated_tokens"] == 6 and sample["completed"] == sample["cancelled"] == 1
            assert set(sample["requests"]) == {"original", "edited"}
            for key, row in sample["requests"].items():
                count = 2 if key == "original" else 4
                matched = 0 if key == "original" else sample["matched_tokens"]
                assert row["prompt_tokens"] == report["prompt_tokens"]
                assert row["matched_tokens"] == [matched] * count
                assert row["tokens"] == reference[key]["tokens"]
                assert row["logprobs"] == pytest.approx(reference[key]["logprobs"], abs=3e-5, rel=3e-5)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_two_image_partial_hit_and_physical_work(family):
    report = harness.benchmark_paged_suffix(family, length=61, suffix=9, images=2, page_size=7, steps=2, repeats=1)
    width, unit = report["prompt_tokens"], report["bytes_per_token"]
    assert width > 61 and report["images"] == 2 and report["max_position_embeddings"] >= width + 2
    pages = 2 * ((width + 2 + 6) // 7)
    assert report["limits"]["max_kv_bytes"] == pages * 7 * unit
    measurements = report["measurements"]
    reference, = measurements["restored"]["samples"]
    for name, summary in measurements.items():
        direct = name == "direct"
        sample, = summary["samples"]
        first, end = sample["first_pages"], sample["end_pages"]
        matched, computed = sample["matched_tokens"], sample["computed_tokens"]
        assert report["media_end"] <= matched == reference["matched_tokens"] < width - report["suffix"]
        assert matched + computed == width and computed > 9
        assert sample["restored_columns"] == (0 if direct else matched)
        assert sample["direct_columns"] == (computed if direct else 0)
        for snapshot in (first, end):
            assert snapshot["cold_forwards"] == snapshot["partial_hits"] == 1
            assert snapshot["full_hits"] == 0 and snapshot["direct_hits"] == int(direct)
            assert snapshot["direct_columns"] == sample["direct_columns"]
            assert snapshot["restored_columns"] == sample["restored_columns"]
        borrowed = first["borrowed_pages"]
        assert borrowed * 7 >= matched and first["logical_pages"] == pages
        assert first["active_pages"] == pages - borrowed
        assert sample["pool_bytes"] == report["limits"]["max_kv_bytes"]
        assert sample["active_kv_bytes"] == (pages - borrowed) * 7 * unit
        assert sample["used_kv_bytes"] == (2 * width + 1 - borrowed * 7) * unit
        assert sample["resident_bytes"] == 0
        assert end["active_pages"] == end["borrowed_pages"] == end["idle_pages"] == 0


def test_combined_image_context_and_single_step():
    state = torch.get_rng_state()
    model, row, width, media_end, limits = harness._prepare("llama4", 314, 4096, 13, 2, 3, 16, torch.device("cpu"))
    assert torch.equal(state, torch.get_rng_state())
    left, right, question = row
    assert not torch.equal(left, right) and len(question) == 4096
    assert 0 < media_end <= width - len(question)
    assert model.config.text_config.max_position_embeddings >= width + 3 > 4096
    assert limits.max_decode_tokens == width + 3 and limits.max_prefill_tokens == width

    report = harness.benchmark_paged_suffix(length=512, suffix=5, images=2, page_size=1, steps=1, repeats=1)
    assert report["max_position_embeddings"] >= report["prompt_tokens"] + 2 > 512
    for summary in report["measurements"].values():
        sample, = summary["samples"]
        assert sample["computed_tokens"] == 5
        assert sample["matched_tokens"] == report["prompt_tokens"] - 5
        assert len(sample["requests"]["edited"]["tokens"]) == 2


@pytest.mark.parametrize("direct, measure, name, field", [
    (True, False, "edited", "tokens"), (True, True, "edited", "logprobs"), (False, True, "original", "tokens"),
])
def test_drift_fails_during_warmup_or_measurement(monkeypatch, direct, measure, name, field):
    trace = harness._trace

    def corrupt(*args, **kwargs):
        sample = trace(*args, **kwargs)
        if kwargs["direct"] == direct and kwargs["measure"] == measure:
            sample["requests"][name][field][-1] += 1
        return sample

    monkeypatch.setattr(harness, "_trace", corrupt)
    with pytest.raises(AssertionError, match=f"request {name}"):
        harness.benchmark_paged_suffix("qwen3_vl", length=48, suffix=3, steps=2, repeats=1)


def test_cli_writes_exclusively_and_restores_threads(tmp_path, capsys):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--length", "64", "--suffix", "7", "--images", "2",
            "--steps", "2", "--page-size", "8", "--repeats", "1", "--seed", "2026", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    trace = json.loads(data)
    assert json.loads(capsys.readouterr().out) == trace
    assert trace["family"] == "qwen2_5_vl" and trace["question_length"] == 64
    assert trace["suffix"] == 7 and trace["images"] == 2
    assert trace["steps"] == 2 and trace["page_size"] == 8 and trace["seed"] == 2026
    assert trace["repeats"] == trace["threads"] == 1
    with pytest.raises(SystemExit) as error:
        harness.main(args)
    assert error.value.code == 2
    assert path.read_bytes() == data
    with pytest.raises(SystemExit) as error:
        harness.main(["--suffix", "0"])
    assert error.value.code == 2
    assert torch.get_num_threads() == threads
