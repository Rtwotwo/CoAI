"""CPU checks for prepared image reuse, paired timings and output streams.

https://docs.pytorch.org/docs/stable/benchmark_utils.html
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.harness import prepared_images as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"page_size": False}, {"length": 6, "page_size": 7},
    {"steps": 0}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_prepared_images(**options)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_paired_streams_and_cleanup(family):
    report = harness.benchmark_prepared_images(family, length=61, steps=2, repeats=1)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.prepared_images.v1" and report["synthetic"]
    assert report["family"] == family and report["device"] == "cpu" and report["gpu"] is None
    assert report["images"] == 4 and report["unique_images"] == 2
    assert report["media_start"] == 62 and report["suffixes"] == [1, 7, 23, 47]
    assert len(set(report["edit_markers"]["cold"] + report["edit_markers"]["warm"])) == 8
    assert report["max_logprob_error"] == {"raw": 0., "prepared": 0.}
    methods = report["measurements"]
    assert list(methods) == ["raw", "prepared"]
    reference, = methods["raw"]["samples"]
    for name, method in methods.items():
        prepared = name == "prepared"
        assert method["prepared_images"] is prepared
        assert method["decode_backend"] == "paged" and method["plan_on_cpu"] and method["share_prefix_pages"]
        assert method["batch_vision"] and method["batch_suffix"] and method["direct_suffix"]
        pair, = method["samples"]
        setup = pair["prepared_before"]
        assert setup["images"] == setup["prepared"] == (2 if prepared else 0)
        assert setup["uses"] == setup["released"] == 0
        assert setup["max_bytes"] == method["max_prepared_image_bytes"] == (32 << 20 if prepared else 0)
        assert 0 <= setup["tensor_bytes"] <= setup["max_bytes"]
        assert bool(setup["tensor_bytes"]) == prepared
        cold = pair["cold"]["vision"]
        assert cold["misses"] == cold["coalesced"] == cold["images"] == 2
        assert cold["batches"] == 1 and cold["hits"] == 0
        assert 0 < cold["tensor_bytes"] <= cold["max_bytes"] == method["vision_cache_bytes"]
        assert pair["warm"]["vision_before"] == cold
        assert pair["warm"]["vision"] == {**cold, "hits": 4}
        for i, phase in enumerate(("cold", "warm"), 1):
            burst = pair[phase]
            assert burst["prepared"] == {**setup, "uses": 4 * i if prepared else 0}
            assert burst["requests"] == reference[phase]["requests"]
            assert burst["generated_tokens"] == 14 and burst["matched_tokens"] == 56
            assert burst["prefill_strategy"] == "packed_suffix"
            assert burst["computed_tokens"] == sum(report["prompt_tokens"].values()) - 62 - 4 * 56
            assert burst["first_pages"]["borrowed_pages"] == 32
            assert burst["end_pages"]["logical_pages"] == 0
            assert burst["completed"] == 4 * i and burst["cancelled"] == i
        assert pair["prepared_after_clear"] == {
            **pair["warm"]["prepared"], "images": 0, "tensor_bytes": 0, "released": setup["prepared"],
        }


def test_fresh_engines_reuse_and_timing_boundaries(monkeypatch):
    runs = []

    class Observed(harness.ContinuousBatcher):
        def __init__(self, model, limits, **options):
            super().__init__(model, limits, **options)
            self.handles, self.rows = [], []
            self.ticks = self.readings = 0
            self.options = options
            runs.append(self)

        def prepare_image(self, image, **kwargs):
            handle = super().prepare_image(image, **kwargs)
            self.handles.append((image, handle))
            self.ticks += 1
            return handle

        def submit(self, request_id, row, **kwargs):
            self.rows.append(row)
            self.ticks += 1
            return super().submit(request_id, row, **kwargs)

        def step(self):
            self.ticks += 1
            return super().step()

        def cancel(self, request_id):
            self.ticks += 1
            return super().cancel(request_id)

        def page_info(self):
            # Make inclusion of the live snapshot in elapsed_ms easy to detect.
            self.ticks += 100
            return super().page_info()

    def clock(device):
        assert device.type == "cpu"
        engine = runs[-1]
        engine.readings += 1
        return engine.ticks * len(runs) / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    monkeypatch.setattr(harness, "_clock", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_prepared_images(length=21, steps=1, repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [len(engine.handles) for engine in runs] == [0, 2, 0, 2, 2, 0]
    assert [bool(engine.readings) for engine in runs] == [False, False, True, True, True, True]
    for engine in runs:
        assert engine.model is runs[0].model and engine.limits == runs[0].limits
        budget = 32 << 20 if engine.handles else 0
        assert engine.options == {**runs[0].options, "max_prepared_image_bytes": budget}
        assert engine.rows[0] == engine.rows[5] == runs[0].rows[0]
        images = []
        for offset, phase in ((0, "cold"), (5, "warm")):
            edits = engine.rows[offset + 1:offset + 5]
            assert [row[0][-1] for row in edits] == report["edit_markers"][phase]
            assert all(row[0][:-1] == engine.rows[0][0][:-1] for row in edits)
            images.extend(row[1] for row in edits)
        if engine.handles:
            assert all(image is engine.handles[i % 2][1] for i, image in enumerate(images))
            images = [image for image, _ in engine.handles]
        else:
            assert len({image.data_ptr() for image in images}) == 8
        assert all(torch.equal(image, runs[0].rows[i % 2 + 1][1]) for i, image in enumerate(images))
        assert not torch.equal(images[0], images[1])

    for name, order in (("raw", (3, 6)), ("prepared", (4, 5))):
        method = report["measurements"][name]
        samples, medians = method["samples"], method["medians"]
        for run, pair in zip(order, samples, strict=True):
            assert pair["prepare_ms"] == pytest.approx(2 * run if name == "prepared" else 0)
            assert pair["total_ms"] == pytest.approx(pair["prepare_ms"] + 14 * run)
        for key in ("prepare_ms", "total_ms"):
            assert medians[key] == median(pair[key] for pair in samples)
        for phase in ("cold", "warm"):
            for key, factor in (("submit_ms", 4), ("step_ms", 1), ("elapsed_ms", 7)):
                values = [pair[phase][key] for pair in samples]
                assert values == pytest.approx([factor * run for run in order])
                assert medians[phase][key] == median(values)


@pytest.mark.parametrize("call, field", [(4, "tokens"), (5, "logprobs"), (8, "tokens")])
def test_stream_drift_in_warmup_or_measurement_fails(monkeypatch, call, field):
    burst = harness._burst
    calls = 0

    def corrupt(*args, **kwargs):
        nonlocal calls
        result = burst(*args, **kwargs)
        calls += 1
        if calls == call:
            result["requests"]["edit2"][field][-1] += 1
        return result

    monkeypatch.setattr(harness, "_burst", corrupt)
    with pytest.raises(AssertionError, match="request edit2"):
        harness.benchmark_prepared_images(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("fault", ["use", "cleanup"])
def test_bad_prepared_counters_fail(monkeypatch, fault):
    class Broken(harness.ContinuousBatcher):
        def prepared_image_info(self):
            info = super().prepared_image_info()
            if fault == "use" and info.uses:
                return replace(info, uses=info.uses + 1)
            if fault == "cleanup" and info.released:
                return replace(info, images=1)
            return info

    monkeypatch.setattr(harness, "ContinuousBatcher", Broken)
    with pytest.raises(AssertionError, match=fault):
        harness.benchmark_prepared_images(length=21, steps=1, repeats=1)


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
    for bad in (args, ["--length", "0"], ["--rep", "1"]):
        with pytest.raises(SystemExit) as error:
            harness.main(bad)
        assert error.value.code == 2 and path.read_bytes() == data
    monkeypatch.setattr(harness, "benchmark_prepared_images", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
