"""Exercise concurrent paged edits and their benchmark on CPU."""

from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.harness import packed_suffix as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"length": True}, {"length": 1.5}, {"suffixes": None},
    {"suffixes": 1}, {"suffixes": "17"}, {"suffixes": ()}, {"suffixes": [1]}, {"suffixes": (1, 0)},
    {"suffixes": (False, 2)}, {"suffixes": (1, 2.5)}, {"suffixes": (1, 4097)}, {"suffixes": (1,) * 128},
    {"images": True}, {"images": 0}, {"images": 3}, {"images": 1.0}, {"steps": 0}, {"steps": False},
    {"page_size": 0}, {"page_size": 1.5}, {"page_size": 2**30}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_packed_suffix(**options)


@pytest.mark.parametrize("images, page_size", [(1, 128), (2, 16)])
def test_all_images_must_fit_in_reusable_pages(images, page_size):
    with pytest.raises(ValueError, match="longer unchanged prefix"):
        harness.benchmark_packed_suffix(length=8, images=images, page_size=page_size, repeats=1)


def test_long_prefix_and_distinct_tails():
    state = torch.get_rng_state()
    suffixes = (23, 1, 7)
    model, rows, widths, media_end, limits = harness._prepare(
        "llama4", 314, 4096, suffixes, 2, 3, 16, torch.device("cpu"),
    )
    assert torch.equal(state, torch.get_rng_state())
    left, right, original = rows["original"]
    assert not torch.equal(left, right) and len(original) == 4097
    assert 0 < media_end <= widths["original"] - len(original)
    assert model.config.text_config.max_position_embeddings >= max(widths.values()) + 3 > 4096
    assert limits.max_active == 4 and limits.max_waiting == 3
    assert limits.max_prefill_tokens == sum(widths.values()) - widths["original"]
    assert limits.max_decode_tokens == limits.max_prefill_tokens + 9
    markers = set()
    for row, size in zip(rows.values(), (1, *suffixes), strict=True):
        assert torch.equal(row[0], left) and torch.equal(row[1], right)
        assert row[-1][:4096] == original[:4096]
        assert len(row[-1]) == 4096 + size
        markers.add(row[-1][4096])
    assert len(markers) == len(rows) and markers.isdisjoint(model.config.media_ids)


def test_paired_replays_and_clock_boundaries(monkeypatch):
    runs, boundaries = [], []

    class ObservedBatcher(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert kwargs["share_prefix_pages"] and kwargs["direct_suffix"]
            assert kwargs["decode_backend"] == "paged"
            runs.append((kwargs["batch_suffix"], [], [], []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append((request_id, row))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            events = super().step()
            runs[-1][2].append([e.request_id for e in events])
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
    monkeypatch.setattr(harness.paged_suffix, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_packed_suffix(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.packed_suffix.v1" and report["synthetic"] is True
    assert report["family"] == "llama4" and report["dtype"] == "torch.float32"
    assert report["question_length"] == 256 and report["suffixes"] == [1, 7, 23] and report["images"] == 1
    assert report["steps"] == 3 and report["page_size"] == 16 and report["seed"] == 314
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [run[0] for run in runs] == [False, True, False, True, True, False]
    assert boundaries == [(i, *counts) for i in range(3, 7) for counts in [(1, 1, 0), (4, 2, 0), (4, 5, 1)]]
    names = ["original", "edit0", "edit1", "edit2"]
    for _, prompts, batches, cancellations in runs:
        assert [name for name, _ in prompts] == names
        assert batches == [names[:1], names, names[1:], names[1:], names[1:]]
        assert cancellations == [("original", 4, 2)]
        assert len({image.data_ptr() for _, (image, _) in prompts}) == 4
        for (_, (image, text)), (_, (pixels, question)) in zip(prompts, runs[0][1], strict=True):
            assert torch.equal(image, pixels) and text == question

    policies = report["measurements"]
    assert list(policies) == ["serial", "packed"]
    reference = policies["serial"]["samples"][0]["requests"]
    assert max(report["max_logprob_error"].values()) < 3e-5
    for name, summary in policies.items():
        assert summary["decode_backend"] == "paged" and summary["share_prefix_pages"]
        assert summary["direct_suffix"] and summary["batch_suffix"] is (name == "packed")
        samples = summary["samples"]
        assert len(samples) == 2
        assert summary["median_first_step_ms"] == median(s["first_step_ms"] for s in samples)
        assert summary["median_elapsed_ms"] == median(s["elapsed_ms"] for s in samples)
        assert summary["peak_first_incremental_bytes"] is summary["peak_incremental_bytes"] is None
        for sample in samples:
            assert sample["first_step_ms"] == pytest.approx(4.)
            assert sample["elapsed_ms"] == pytest.approx(8.)
            assert sample["baseline_bytes"] is None
            assert sample["first_incremental_peak_bytes"] is sample["incremental_peak_bytes"] is None
            assert sample["generated_tokens"] == 14 and sample["completed"] == 3 and sample["cancelled"] == 1
            assert list(sample["requests"]) == names
            for key, row in sample["requests"].items():
                count = 2 if key == "original" else 4
                matched = 0 if key == "original" else sample["matched_tokens"]
                assert row["prompt_tokens"] == report["prompt_tokens"][key]
                assert row["matched_tokens"] == [matched] * count
                assert len(row["tokens"]) == count and row["tokens"] == reference[key]["tokens"]
                assert row["logprobs"] == pytest.approx(reference[key]["logprobs"], abs=3e-5, rel=3e-5)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_two_image_ragged_admission_and_physical_work(family):
    report = harness.benchmark_packed_suffix(
        family, length=61, suffixes=[23, 1, 7], images=2, page_size=7, steps=2, repeats=1,
    )
    widths = report["prompt_tokens"]
    parent, *edits = widths.values()
    assert [width - parent + 1 for width in edits] == [23, 1, 7]
    assert report["max_position_embeddings"] >= max(edits) + 2
    unit = report["bytes_per_token"]
    pages = sum((width + 2 + 6) // 7 for width in widths.values())
    assert report["limits"]["max_kv_bytes"] == pages * 7 * unit
    assert report["limits"]["max_prefill_tokens"] == sum(edits)
    for name, summary in report["measurements"].items():
        packed = name == "packed"
        sample, = summary["samples"]
        strategies = ("packed_suffix",) if packed else ("shared_pages", "shared_prefill")
        assert sample["prefill_strategy"] in strategies
        first, end = sample["first_pages"], sample["end_pages"]
        matched = sample["matched_tokens"]
        assert report["media_end"] <= matched < parent
        assert sample["computed_tokens"] == sum(edits) - 3 * matched
        assert sample["computed_tokens"] < 3 * (max(edits) - matched)
        for snapshot in (first, end):
            assert snapshot["cold_forwards"] == 1 and snapshot["full_hits"] == 0
            assert snapshot["partial_hits"] == snapshot["direct_hits"] == 3
            assert snapshot["direct_columns"] == sample["direct_columns"] == sample["computed_tokens"]
            assert snapshot["padding_columns"] == snapshot["restored_columns"] == 0
            assert snapshot["suffix_batches"] == sample["suffix_batches"] == int(packed)
            assert snapshot["suffix_rows"] == sample["suffix_rows"] == (3 if packed else 0)
        borrowed = first["borrowed_pages"]
        assert first["copied_columns"] == end["copied_columns"] == sum(widths.values()) - borrowed * 7
        assert borrowed * 7 >= 3 * matched and first["logical_pages"] == pages
        assert first["active_pages"] == pages - borrowed
        assert sample["pool_bytes"] == report["limits"]["max_kv_bytes"]
        assert sample["active_kv_bytes"] == (pages - borrowed) * 7 * unit
        assert sample["used_kv_bytes"] == (sum(widths.values()) + 1 - borrowed * 7) * unit
        assert sample["resident_bytes"] == 0
        assert end["logical_pages"] == end["active_pages"] == end["borrowed_pages"] == end["idle_pages"] == 0


def test_one_step_and_equal_length_edits_are_distinct():
    report = harness.benchmark_packed_suffix(length=33, suffixes=(7, 1, 7), page_size=1, steps=1, repeats=1)
    for summary in report["measurements"].values():
        sample, = summary["samples"]
        assert sample["computed_tokens"] == 15
        assert sample["matched_tokens"] == report["prompt_tokens"]["original"] - 1
        assert sample["generated_tokens"] == 8 and sample["completed"] == 3


@pytest.mark.parametrize("packed, measure, name, field", [
    (True, False, "edit1", "tokens"), (True, True, "edit0", "logprobs"), (False, True, "original", "tokens"),
])
def test_drift_fails_during_warmup_or_measurement(monkeypatch, packed, measure, name, field):
    trace = harness._trace

    def corrupt(*args, **kwargs):
        sample = trace(*args, **kwargs)
        if kwargs["packed"] == packed and kwargs["measure"] == measure:
            sample["requests"][name][field][-1] += 1
        return sample

    monkeypatch.setattr(harness, "_trace", corrupt)
    with pytest.raises(AssertionError, match=f"request {name}"):
        harness.benchmark_packed_suffix("qwen3_vl", length=48, suffixes=(1, 5), steps=1, repeats=1)


def test_packed_strategy_must_agree_with_counters(monkeypatch):
    class MisreportedStrategy(harness.ContinuousBatcher):
        @property
        def last_step(self):
            step = super().last_step
            if step is not None and step.prefill_strategy == "packed_suffix":
                return replace(step, prefill_strategy="shared_pages")
            return step

    monkeypatch.setattr(harness, "ContinuousBatcher", MisreportedStrategy)
    with pytest.raises(AssertionError, match="suffix policy"):
        harness.benchmark_packed_suffix(length=48, suffixes=(1, 3), steps=1, repeats=1)


@pytest.mark.parametrize("fault", ["suffix_rows", "padding_columns", "suffix_batches"])
def test_incorrect_packed_accounting_fails(monkeypatch, fault):
    class BrokenCounters(harness.ContinuousBatcher):
        def page_info(self):
            pages = super().page_info()
            if pages.suffix_batches:
                return replace(pages, **{fault: getattr(pages, fault) + 1})
            return pages

    monkeypatch.setattr(harness, "ContinuousBatcher", BrokenCounters)
    with pytest.raises(AssertionError, match="suffix work"):
        harness.benchmark_packed_suffix(length=48, suffixes=(1, 3), steps=1, repeats=1)


def test_cli_strict_json_exclusive_output_and_threads(tmp_path, capsys, monkeypatch):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--length", "64", "--suffixes", "1", "7", "23",
            "--images", "2", "--steps", "2", "--page-size", "8", "--repeats", "1", "--seed", "2026",
            "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    trace = json.loads(data)
    assert json.loads(capsys.readouterr().out) == trace
    assert trace["family"] == "qwen2_5_vl" and trace["question_length"] == 64
    assert trace["suffixes"] == [1, 7, 23] and trace["images"] == 2
    assert trace["steps"] == 2 and trace["page_size"] == 8 and trace["seed"] == 2026
    assert trace["repeats"] == trace["threads"] == 1
    with pytest.raises(SystemExit) as error:
        harness.main(args)
    assert error.value.code == 2 and path.read_bytes() == data
    with pytest.raises(SystemExit) as error:
        harness.main(["--suffixes", "1"])
    assert error.value.code == 2
    monkeypatch.setattr(harness, "benchmark_packed_suffix", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
