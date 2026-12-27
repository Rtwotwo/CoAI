"""CPU checks for shared text, retained images and host planning."""

from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.harness import host_planning as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"device": "invalid"},
    {"seed": True}, {"seed": 2**64}, {"seed": -(2**63) - 1},
    {"length": 0}, {"length": 4097}, {"length": True}, {"length": 1.5},
    {"page_size": 0}, {"page_size": False}, {"page_size": 1.5}, {"length": 6, "page_size": 7},
    {"steps": 0}, {"steps": False}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_host_planning(**options)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_paired_streams_and_cache_reuse(family):
    report = harness.benchmark_host_planning(family, length=61, steps=2, repeats=1)
    assert report["schema"] == "coai.host_planning.v1" and report["synthetic"]
    assert report["family"] == family and report["device"] == "cpu" and report["gpu"] is None
    assert report["images"] == 4 and report["unique_images"] == 2
    assert report["media_start"] == 62 and report["suffixes"] == [1, 7, 23, 47]
    assert len(set(report["edit_markers"]["cold"] + report["edit_markers"]["warm"])) == 8
    methods = report["measurements"]
    assert list(methods) == ["device", "host"]
    assert methods["device"]["plan_on_cpu"] is False and methods["host"]["plan_on_cpu"] is True
    assert report["max_logprob_error"] == {"device": 0., "host": 0.}
    reference, = methods["device"]["samples"]
    for name, method in methods.items():
        assert method["decode_backend"] == "paged" and method["share_prefix_pages"]
        assert method["batch_vision"] and method["batch_suffix"] and method["direct_suffix"]
        pair, = method["samples"]
        cold = pair["cold"]["vision"]
        assert cold["misses"] == cold["coalesced"] == cold["images"] == cold["peak_batch_images"] == 2
        assert cold["batches"] == 1 and cold["hits"] == cold["bypasses"] == cold["evictions"] == 0
        assert 0 < cold["tensor_bytes"] <= cold["max_bytes"] == method["vision_cache_bytes"]
        assert pair["warm"]["vision_before"] == cold
        assert pair["warm"]["vision"] == {**cold, "hits": 4}
        for i, phase in enumerate(("cold", "warm"), 1):
            sample = pair[phase]
            assert sample["requests"] == reference[phase]["requests"]
            assert sample["generated_tokens"] == 14 and sample["matched_tokens"] == 56
            assert sample["prefill_strategy"] == "packed_suffix"
            assert sample["computed_tokens"] == sum(report["prompt_tokens"].values()) - 62 - 4 * 56
            for key, row in sample["requests"].items():
                assert row["matched_tokens"] == ([0, 0] if key == "original" else [56] * 3)
                assert len(row["tokens"]) == len(row["logprobs"]) == len(row["matched_tokens"])
            assert sample["first_pages"]["borrowed_pages"] == 32
            end = sample["end_pages"]
            assert end["full_hits"] == end["logical_pages"] == end["idle_pages"] == 0
            assert end["partial_hits"] == end["direct_hits"] == end["suffix_rows"] == 4 * i
            assert end["suffix_batches"] == end["cold_forwards"] == sample["cancelled"] == i
            assert sample["completed"] == 4 * i
            zero = dict(h2d_bytes=0, d2h_bytes=0, h2d_calls=0, d2h_calls=0)
            assert report["transfer_audit"][name][phase] == {"submit": zero, "step": zero}


def test_fresh_engines_clocks_and_untimed_probes(monkeypatch):
    runs, clocks, probes = [], [], []

    class Observed(harness.ContinuousBatcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            runs.append((kwargs, []))

        def submit(self, request_id, row, **kwargs):
            runs[-1][1].append(row)
            return super().submit(request_id, row, **kwargs)

        def step(self):
            runs[-1][1].append("step")
            return super().step()

    def boundary():
        return len(runs), len(runs[-1][1])

    class Probe:
        def __enter__(self):
            self.start = boundary()
            return self

        def __exit__(self, *args):
            self.end = boundary()
            probes.append((self.start, self.end))

        def report(self):
            assert self.end <= boundary()
            run, index = self.start
            # Distinct payloads expose swapped probes even on a CPU-only build.
            size = 0 if run == 8 and index in (2, 12) else run * 100 + index
            return dict(h2d_bytes=size, d2h_bytes=0, h2d_calls=int(size > 0), d2h_calls=0)

    def clock():
        clocks.append(boundary())
        run, index = clocks[-1]
        return run * index / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    monkeypatch.setattr(harness, "TransferProbe", Probe)
    monkeypatch.setattr(harness, "perf_counter", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_host_planning(repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [opts["plan_on_cpu"] for opts, _ in runs] == [False, True, False, True, True, False, False, True]
    assert clocks == [(i, j) for i in range(3, 7) for j in (2, 6, 7, 10, 12, 16, 17, 20)]
    assert probes == [((i, j), (i, k)) for i in (7, 8) for j, k in ((2, 6), (6, 7), (12, 16), (16, 17))]
    audit = report["transfer_audit"]
    for phase, offset in (("cold", 0), ("warm", 10)):
        assert audit["device"][phase]["submit"]["h2d_bytes"] == 702 + offset
        assert audit["host"][phase]["submit"]["h2d_bytes"] == 0
        assert audit["device"][phase]["step"]["h2d_bytes"] == 706 + offset
        assert audit["host"][phase]["step"]["h2d_bytes"] == 806 + offset
    for options, events in runs:
        assert options == {**runs[0][0], "plan_on_cpu": options["plan_on_cpu"]}
        assert events[0] == events[10]
        images = []
        for offset, phase in ((0, "cold"), (10, "warm")):
            edits = events[offset + 2:offset + 6]
            assert [row[0][-1] for row in edits] == report["edit_markers"][phase]
            assert all(row[0][:-1] == events[0][0][:-1] for row in edits)
            images.extend(row[1] for row in edits)
        assert len({image.data_ptr() for image in images}) == 8
        assert all(torch.equal(image, images[i % 2]) for i, image in enumerate(images))
        assert not torch.equal(images[0], images[1])
    for name, method in report["measurements"].items():
        for phase, medians in method["medians"].items():
            for key, factor in (("submit_ms", 4), ("step_ms", 1), ("elapsed_ms", 8)):
                values = [pair[phase][key] for pair in method["samples"]]
                order = (3, 6) if name == "device" else (4, 5)
                assert values == pytest.approx([factor * i for i in order])
                assert medians[key] == median(values)


@pytest.mark.parametrize("run, field", [(4, "tokens"), (5, "logprobs"), (12, "tokens")])
def test_drift_in_warmup_timing_or_audit_fails(monkeypatch, run, field):
    burst = harness._burst
    calls = 0

    def corrupt(*args, **kwargs):
        nonlocal calls
        result = burst(*args, **kwargs)
        calls += 1
        if calls == run:
            result["requests"]["edit2"][field][-1] += 1
        return result

    monkeypatch.setattr(harness, "_burst", corrupt)
    with pytest.raises(AssertionError, match="request edit2"):
        harness.benchmark_host_planning(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("field", ["h2d_bytes", "d2h_calls"])
def test_host_submit_transfers_fail(monkeypatch, field):
    report = harness.TransferProbe.report
    monkeypatch.setattr(harness.TransferProbe, "report", lambda self: {**report(self), field: 1})
    with pytest.raises(AssertionError, match="host submit transfers"):
        harness.benchmark_host_planning(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("fault", ["vision", "pages", "cleanup"])
def test_bad_cache_counters_and_leaks_fail(monkeypatch, fault):
    class Broken(harness.ContinuousBatcher):
        def vision_info(self):
            info = super().vision_info()
            return replace(info, hits=3) if fault == "vision" and info.hits else info

        def page_info(self):
            info = super().page_info()
            return replace(info, idle_pages=1) if fault == "pages" and self.idle else info

        def clear_namespace(self, namespace):
            return 0 if fault == "cleanup" else super().clear_namespace(namespace)

    monkeypatch.setattr(harness, "ContinuousBatcher", Broken)
    with pytest.raises(AssertionError, match=fault):
        harness.benchmark_host_planning(length=21, steps=1, repeats=1)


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
    monkeypatch.setattr(harness, "benchmark_host_planning", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
