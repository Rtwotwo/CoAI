"""CPU checks for packed decoder edits with and without vision batching."""

from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.harness import vision_suffix as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"},
    {"seed": True}, {"seed": 2**64}, {"seed": -(2**63) - 1},
    {"length": 0}, {"length": 4097}, {"length": True}, {"length": 1.5},
    {"page_size": 0}, {"page_size": False}, {"page_size": 1.5}, {"length": 6, "page_size": 7},
    {"steps": 0}, {"steps": False}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_trace_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_vision_suffix(**options)


def test_long_text_parent_and_independent_edits():
    state = torch.get_rng_state()
    model, rows, widths, limits = harness._prepare("llama4", 314, 4096, 3, 16, torch.device("cpu"))
    assert torch.equal(state, torch.get_rng_state())
    assert model.config.text_config.max_position_embeddings >= max(widths.values()) + 3 > 4096
    assert limits.max_active == 5 and limits.max_waiting == 4
    assert limits.max_prefill_tokens == sum(widths.values()) - widths["original"]
    assert limits.max_decode_tokens == limits.max_prefill_tokens + 12
    original, = rows["original"]
    assert len(original) == widths["original"] == 4097
    markers = {original[-1]}
    for i, size in enumerate((1, 7, 23, 47)):
        text, pixels, tail = rows[f"edit{i}"]
        assert text[:-1] == original[:-1] and len(tail) == size
        markers.add(text[-1])
        assert pixels.shape == (3, 16, 16)
    assert len(markers) == 5 and markers.isdisjoint(model.config.media_ids)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_all_edits_pack_with_two_new_projections(family):
    report = harness.benchmark_vision_suffix(family, length=61, steps=2, repeats=1)
    assert report["images"] == 4 and report["unique_images"] == 2
    wide = family in ("qwen3_vl", "qwen2_5_vl", "mistral3", "ministral3_vl")
    assert report["image_shapes"] == [[3, 16, 16], [3, 16, 32 if wide else 16]] * 2
    widths = report["prompt_tokens"]
    parent, *edits = widths.values()
    assert report["media_start"] == parent == 62 and len(set(edits)) == 4
    unit = report["bytes_per_token"]
    pages = sum((n + 2 + 6) // 7 for n in widths.values())
    assert report["limits"]["max_kv_bytes"] == pages * 7 * unit
    assert report["limits"]["max_prefill_tokens"] == sum(edits)
    methods = report["measurements"]
    assert list(methods) == ["serial", "batched"]
    reference, = methods["serial"]["samples"]
    assert max(report["max_logprob_error"].values()) < 3e-5
    for name, method in methods.items():
        assert method["decode_backend"] == "paged" and method["share_prefix_pages"]
        assert method["direct_suffix"] and method["batch_suffix"]
        assert method["batch_vision"] is (name == "batched") and method["vision_cache_bytes"] == 0
        sample, = method["samples"]
        assert sample["prefill_strategy"] == "packed_suffix"
        assert sample["matched_tokens"] == 56 < report["media_start"]
        assert sample["computed_tokens"] == sample["direct_columns"] == sum(edits) - 4 * 56
        assert sample["generated_tokens"] == 14 and sample["completed"] == 4 and sample["cancelled"] == 1
        for key, request in sample["requests"].items():
            expected = reference["requests"][key]
            assert request["prompt_tokens"] == widths[key]
            assert request["matched_tokens"] == ([0, 0] if key == "original" else [56] * 3)
            assert request["tokens"] == expected["tokens"]
            assert request["logprobs"] == pytest.approx(expected["logprobs"], abs=3e-5, rel=0)
        first, end = sample["first_pages"], sample["end_pages"]
        for snapshot in (first, end):
            assert snapshot["cold_forwards"] == 1 and snapshot["full_hits"] == 0
            assert snapshot["partial_hits"] == snapshot["direct_hits"] == 4
            assert snapshot["suffix_batches"] == sample["suffix_batches"] == 1
            assert snapshot["suffix_rows"] == sample["suffix_rows"] == 4
            assert snapshot["padding_columns"] == snapshot["restored_columns"] == 0
            assert snapshot["direct_columns"] == sample["computed_tokens"]
        assert first["borrowed_pages"] == 4 * 8 and first["logical_pages"] == pages
        assert sample["pool_bytes"] == report["limits"]["max_kv_bytes"]
        assert sample["active_kv_bytes"] == (pages - 4 * 8) * 7 * unit
        assert sample["used_kv_bytes"] == (sum(widths.values()) - 4 * 56 + 1) * unit
        assert sample["resident_bytes"] == 0
        assert end["logical_pages"] == end["active_pages"] == end["borrowed_pages"] == end["idle_pages"] == 0
        before, after = sample["parent_vision"], sample["vision"]
        if name == "serial":
            assert before is after is None
        else:
            assert not any(before.values())
            assert after["batches"] == 1 and after["peak_batch_images"] == 2
            assert after["misses"] == after["coalesced"] == after["bypasses"] == 2
            assert after["hits"] == after["evictions"] == 0
            assert after["images"] == after["tensor_bytes"] == after["max_bytes"] == 0


def test_paired_clocks_and_parent_counters(monkeypatch):
    runs, boundaries = [], []

    class ObservedBatcher(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert kwargs["share_prefix_pages"] and kwargs["direct_suffix"] and kwargs["batch_suffix"]
            assert kwargs["vision_cache_bytes"] == 0
            runs.append((kwargs["batch_vision"], [], [], []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append((request_id, row))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            events = super().step()
            runs[-1][2].append([event.request_id for event in events])
            return events

        def vision_info(self):
            batched, _, batches, snapshots = runs[-1]
            assert batched
            snapshots.append(len(batches))
            # Simulate prior cold projection work to distinguish deltas from totals.
            info = super().vision_info()
            return replace(info, batches=info.batches + 1, hits=info.hits + 1, coalesced=info.coalesced + 1,
                           misses=info.misses + 1, peak_batch_images=max(info.peak_batch_images, 1))

    def clock():
        _, prompts, batches, snapshots = runs[-1]
        boundaries.append((len(runs), len(prompts), len(batches), len(snapshots)))
        return len(runs) + len(batches) / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", ObservedBatcher)
    monkeypatch.setattr(harness.paged_suffix, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_vision_suffix(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.vision_suffix.v1" and report["synthetic"]
    assert report["family"] == "llama4" and report["dtype"] == "torch.float32"
    assert report["question_length"] == 128 and report["suffixes"] == [1, 7, 23, 47]
    assert report["steps"] == 3 and report["page_size"] == 7 and report["seed"] == 314
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [run[0] for run in runs] == [False, True, False, True, True, False]
    assert boundaries == [(i, prompts, steps, int(runs[i - 1][0])) for i in range(3, 7)
                          for prompts, steps in ((1, 1), (5, 2), (5, 5))]
    names = ["original", "edit0", "edit1", "edit2", "edit3"]
    for batched, prompts, batches, snapshots in runs:
        assert [name for name, _ in prompts] == names
        assert batches == [names[:1], names, names[1:], names[1:], names[1:]]
        assert snapshots == ([1, 5] if batched else [])
        images = [row[1] for _, row in prompts[1:]]
        assert len({image.data_ptr() for image in images}) == 4
        assert torch.equal(images[0], images[2]) and torch.equal(images[1], images[3])
        assert not torch.equal(images[0], images[1])
    for method in report["measurements"].values():
        samples = method["samples"]
        assert len(samples) == 2
        assert method["median_first_step_ms"] == median(s["first_step_ms"] for s in samples)
        assert method["median_elapsed_ms"] == median(s["elapsed_ms"] for s in samples)
        assert method["peak_first_incremental_bytes"] is method["peak_incremental_bytes"] is None
        for sample in samples:
            assert sample["first_step_ms"] == pytest.approx(1.)
            assert sample["elapsed_ms"] == pytest.approx(4.)
            assert sample["baseline_bytes"] is None
            assert sample["first_incremental_peak_bytes"] is sample["incremental_peak_bytes"] is None
            if method["batch_vision"]:
                assert sample["parent_vision"]["misses"] == 1 and sample["vision"]["misses"] == 3
                assert sample["parent_vision"]["batches"] == 1 and sample["vision"]["batches"] == 2


@pytest.mark.parametrize("batched, measure, name, field", [
    (True, False, "edit1", "tokens"), (True, True, "edit3", "logprobs"), (False, True, "original", "tokens"),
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
        harness.benchmark_vision_suffix("qwen3_vl", length=21, steps=1, repeats=1)


@pytest.mark.parametrize("field", ["misses", "coalesced", "batches", "hits", "peak_batch_images", "tensor_bytes"])
def test_incorrect_projection_counts_or_retention_fail(monkeypatch, field):
    class BrokenVision(harness.ContinuousBatcher):
        def vision_info(self):
            info = super().vision_info()
            return replace(info, **{field: getattr(info, field) + 1}) if info.misses else info

    monkeypatch.setattr(harness, "ContinuousBatcher", BrokenVision)
    with pytest.raises(AssertionError, match="vision"):
        harness.benchmark_vision_suffix(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("field", ["suffix_rows", "idle_pages"])
def test_incomplete_pack_or_leaked_pages_fail(monkeypatch, field):
    class BrokenPages(harness.ContinuousBatcher):
        def page_info(self):
            info = super().page_info()
            if field == "suffix_rows":
                return replace(info, suffix_rows=3)
            return replace(info, idle_pages=1) if self.idle else info

    monkeypatch.setattr(harness, "ContinuousBatcher", BrokenPages)
    with pytest.raises(AssertionError, match="suffix work|pages to be released"):
        harness.benchmark_vision_suffix(length=21, steps=1, repeats=1)


def test_cli_strict_json_exclusive_output_and_threads(tmp_path, capsys, monkeypatch):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--length", "32", "--page-size", "1",
            "--steps", "1", "--repeats", "1", "--seed", "2026", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    report = json.loads(data)
    assert json.loads(capsys.readouterr().out) == report
    assert report["family"] == "qwen2_5_vl" and report["question_length"] == 32
    assert report["steps"] == report["page_size"] == report["threads"] == report["repeats"] == 1
    assert report["seed"] == 2026
    for method in report["measurements"].values():
        sample, = method["samples"]
        assert sample["matched_tokens"] == 32 and sample["generated_tokens"] == 10
    with pytest.raises(SystemExit) as error:
        harness.main(args)
    assert error.value.code == 2 and path.read_bytes() == data
    with pytest.raises(SystemExit) as error:
        harness.main(["--length", "0"])
    assert error.value.code == 2
    monkeypatch.setattr(harness, "benchmark_vision_suffix", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
