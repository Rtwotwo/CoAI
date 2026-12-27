"""CPU coverage of the LLaVA-NeXT tile budget benchmark.

https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import replace
import json
import math
from statistics import median

import pytest
import torch

from coai.harness import anyres_budget as harness


@pytest.mark.parametrize("options", [
    {"device": "meta"}, {"length": 0}, {"length": 4097}, {"length": 6, "page_size": 7},
    {"page_size": False}, {"steps": 0}, {"repeats": True}, {"repeats": -1},
    {"seed": False}, {"seed": 2**64}, {"seed": -(2**63) - 1},
    {"max_tiles": None}, {"max_tiles": True}, {"max_tiles": 1.0}, {"max_tiles": 0}, {"max_tiles": -1},
    {"tile_size": False}, {"tile_size": 8.0}, {"tile_size": 0}, {"tile_size": -4}, {"tile_size": 10},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_anyres_budget(**options)


@pytest.mark.parametrize("cap, side, calls, peak_images, split", [
    (2, 16, [2, 2, 2, 2], 2, 2),
    (1, 4, [1] * 8, 1, 2),
    (3, 8, [3, 3, 2], 1, 1),
    (5, 12, [5, 3], 2, 1),
    (9, 8, [8], 2, 0),
])
def test_native_tiles_and_warm_edit(cap, side, calls, peak_images, split):
    report = harness.benchmark_anyres_budget(length=17, steps=2, repeats=1, max_tiles=cap, tile_size=side)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.anyres_budget.v1" and report["synthetic"]
    assert report["family"] == "llava_next" and report["dtype"] == "torch.float32"
    assert report["device"] == "cpu" and report["gpu"] is None
    assert report["images"] == report["unique_images"] == 2
    assert report["tile_size"] == side and report["patch_size"] == 4 and report["max_tiles"] == cap
    assert report["image_shapes"] == [[3, side, 2 * side], [3, 2 * side, 2 * side]]
    assert report["tiles_per_image"] == [3, 5] and report["media_start"] == 18
    assert report["edit_markers"]["cold"] != report["edit_markers"]["warm"]
    tile_bytes, p = 3 * side**2 * 4, side // 4
    assert report["tile_input_bytes"] == tile_bytes and report["tile_patches"] == p**2
    # The processor pads to two five-view rows. CLIP visits eight real views.
    assert report["processor_pixel_bytes"] == 10 * tile_bytes
    # Each detail raster adds a newline after every visible row.
    image_tokens = 8 * p**2 + 3 * p
    assert report["prompt_tokens"] == 17 + 3 + image_tokens
    assert report["projection_bytes"] == image_tokens * 32 * 4
    assert 0 < report["logprob_atol"] <= 1e-5
    assert all(0 <= x <= report["logprob_atol"] for x in report["max_logprob_error"].values())

    methods = report["measurements"]
    assert list(methods) == ["count_only", "capped"]
    reference, = methods["count_only"]["samples"]
    for name, method in methods.items():
        capped = name == "capped"
        sizes = calls if capped else [8]
        peak = max(sizes)
        touched = peak_images if capped else 2
        assert method["decode_backend"] == "paged" and method["share_prefix_pages"]
        assert method["batch_vision"] and method["direct_suffix"] and method["plan_on_cpu"]
        assert method["max_vision_batch_images"] == 2
        assert method["max_vision_batch_tiles"] == (cap if capped else None)
        assert method["warmup_clip_calls"] == {
            "cold": [{"tiles": n, "input_bytes": n * tile_bytes} for n in sizes], "warm": [],
        }
        pair, = method["samples"]
        cold, warm = pair["cold"], pair["warm"]
        assert cold["work_info"] == warm["work_info"] == {
            "images": 2, "batches": len(sizes), "peak_images": touched,
            "input_bytes": 8 * tile_bytes, "patches": 8 * p**2,
            "padding_bytes": 0, "padding_patches": 0,
            "peak_input_bytes": peak * tile_bytes, "peak_patches": peak * p**2,
        }
        tiles = {"tiles": 8, "peak_tiles": peak, "split_images": split} if capped else None
        assert cold["anyres_work_info"] == warm["anyres_work_info"] == tiles
        assert cold["vision"]["images"] == cold["vision"]["misses"] == 2
        assert cold["vision"]["hits"] == cold["vision"]["coalesced"] == 0
        assert cold["vision"]["tensor_bytes"] == report["projection_bytes"] == method["vision_cache_bytes"]
        assert warm["vision"] == {**cold["vision"], "hits": 2}
        assert warm["pages"]["direct_hits"] == warm["pages"]["partial_hits"] == 1
        for phase, matched in (("cold", 0), ("warm", 14)):
            row = pair[phase]
            assert row["matched_tokens"] == matched
            assert row["computed_tokens"] == report["prompt_tokens"] - matched
            assert len(row["tokens"]) == len(row["logprobs"]) == 3
            assert row["tokens"] == reference[phase]["tokens"]
            assert all(math.isfinite(x) for x in row["logprobs"])
            assert row["logprobs"] == pytest.approx(reference[phase]["logprobs"], abs=1e-5, rel=0)
            assert 0 <= row["first_step_ms"] <= row["elapsed_ms"]
            assert row["baseline_bytes"] is row["first_incremental_peak_bytes"] is None
            assert row["incremental_peak_bytes"] is None
            assert method["peak_first_incremental_bytes"][phase] is method["peak_incremental_bytes"][phase] is None


def test_stress_geometry_expands_context_without_running_large_prefill():
    model, _, limits, geometry = harness._prepare(torch.device("cpu"), 128, 3, 7, 314, 64)
    assert model.config.vision_config.image_size == 64
    assert model.config.vision_config.patch_size == 4
    assert geometry.tile_patches == 256 and geometry.tile_input_bytes == 3 * 64**2 * 4
    assert geometry.tiles_per_image == [3, 5]
    assert limits.max_prefill_tokens == 128 + 3 + 8 * 256 + 3 * 16
    assert model.config.text_config.max_position_embeddings >= limits.max_decode_tokens > 512


def test_fresh_alternating_pairs_and_untimed_hooks(monkeypatch):
    runs = []

    class Observed(harness.ContinuousBatcher):
        def __init__(self, model, limits, **options):
            super().__init__(model, limits, **options)
            self.cap = options["max_vision_batch_tiles"]
            self.rows = []
            runs.append(self)

        def submit(self, name, row, **kwargs):
            self.rows.append(row)
            assert bool(self.model.vision_tower._forward_pre_hooks) == (len(runs) <= 2)
            return super().submit(name, row, **kwargs)

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    state = torch.get_rng_state()
    report = harness.benchmark_anyres_budget(length=14, steps=1, repeats=2, tile_size=8)
    assert torch.equal(state, torch.get_rng_state())
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [run.cap for run in runs] == [None, 2, None, 2, 2, None]
    for run in runs:
        assert run.model is runs[0].model and run.limits == runs[0].limits
        assert not run.model.vision_tower._forward_pre_hooks
        cold, warm = run.rows
        assert cold[0][:-1] == warm[0][:-1] and cold[0][-1] != warm[0][-1]
        for i in (1, 3):
            assert torch.equal(cold[i], warm[i]) and torch.equal(cold[i], runs[0].rows[0][i])
            assert cold[i].data_ptr() != warm[i].data_ptr()
    for method in report["measurements"].values():
        assert len(method["samples"]) == 2
        for phase in ("cold", "warm"):
            for key in ("first_step_ms", "elapsed_ms"):
                assert method["medians"][phase][key] == median(s[phase][key] for s in method["samples"])


@pytest.mark.parametrize("call, fault", [
    (3, "tokens"), (4, "nan"), (5, "matched_tokens"), (6, "vision"), (7, "logprobs"), (8, "work_info"),
])
def test_reject_warmup_and_timed_drift(monkeypatch, call, fault):
    original = harness._request
    count = 0

    def corrupt(*args):
        nonlocal count
        row = original(*args)
        count += 1
        if count == call:
            if fault == "nan":
                row["logprobs"][-1] = math.nan
            elif fault in ("vision", "work_info"):
                row[fault]["batches"] += 1
            elif fault == "matched_tokens":
                row[fault] += 1
            else:
                row[fault][-1] += 1
        return row

    monkeypatch.setattr(harness, "_request", corrupt)
    with pytest.raises(AssertionError, match="tokens|log probability|tower work|cache accounting"):
        harness.benchmark_anyres_budget(length=7, steps=1, repeats=1, tile_size=8)


def test_reject_incorrect_split_count(monkeypatch):
    original = harness.ContinuousBatcher.anyres_work_info

    def corrupt(engine):
        return replace(original(engine), split_images=0)

    monkeypatch.setattr(harness.ContinuousBatcher, "anyres_work_info", corrupt)
    with pytest.raises(AssertionError, match="tower work"):
        harness.benchmark_anyres_budget(length=7, steps=1, repeats=1, tile_size=8)


def test_peak_accounting_from_simulated_allocator_readings(monkeypatch):
    original = harness._request

    def request(engine, phase, row, matched, steps, measure):
        result = original(engine, phase, row, matched, steps, measure)
        if measure:
            result["baseline_bytes"] = 1000 if phase == "cold" else 2000
            result["first_incremental_peak_bytes"] = 10
        return result

    # Four timed pairs in alternating order. Warm baselines include retained state.
    readings = iter([1020, 2030, 1040, 2050, 1030, 2060, 1050, 2020])
    monkeypatch.setattr(harness, "_request", request)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: next(readings))
    report = harness.benchmark_anyres_budget(length=7, steps=1, repeats=2, tile_size=8)
    baseline, capped = report["measurements"].values()
    assert baseline["peak_incremental_bytes"] == {"cold": 50, "warm": 30}
    assert capped["peak_incremental_bytes"] == {"cold": 40, "warm": 60}
    assert capped["peak_first_incremental_bytes"] == {"cold": 10, "warm": 10}
    assert capped["samples"][1]["warm"]["incremental_peak_bytes"] == 60


def test_cli_strict_json_and_exclusive_output(tmp_path, capsys, monkeypatch):
    path = tmp_path / "anyres-budget.json"
    args = ["--device", "cpu", "--length", "8", "--page-size", "1", "--steps", "1", "--repeats", "1",
            "--seed", "2026", "--max-tiles", "3", "--tile-size", "8", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    report = json.loads(data)
    assert json.loads(capsys.readouterr().out) == report
    assert report["max_tiles"] == 3 and report["tile_size"] == 8 and report["question_length"] == 8
    assert report["steps"] == report["page_size"] == report["threads"] == report["repeats"] == 1
    assert report["seed"] == 2026
    for bad in (args, ["--max-tiles", "0"], ["--tile-size", "7"], ["--rep", "1"]):
        with pytest.raises(SystemExit) as error:
            harness.main(bad)
        assert error.value.code == 2 and path.read_bytes() == data
    monkeypatch.setattr(harness, "benchmark_anyres_budget", lambda **kwargs: {"score": math.nan})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
