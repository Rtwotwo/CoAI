"""CPU checks for independent projection budgets, paired replay and CLI output.

https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import json
import math
from statistics import median
from types import SimpleNamespace

import pytest
import torch

from coai.harness import vision_budget as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"page_size": False}, {"length": 6, "page_size": 7},
    {"steps": 0}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_vision_budget(**options)


def test_partial_patch_edges_and_indivisible_crops():
    config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=14))
    # SmolVLM counts the full mask payload even on incomplete patch edges.
    pixels = torch.empty(1, 2, 3, 512, 512, dtype=torch.float16)
    mask = torch.zeros(1, 2, 512, 512, dtype=torch.bool)
    cost = harness._cost(config, {"pixel_values": pixels, "pixel_attention_mask": mask})
    assert (cost.units, cost.input_bytes, cost.patches) == (2, 2 * 512**2 * 7, 2 * 36**2)
    config.vision_config.patch_size = (4, 6)
    crops = torch.empty(2, 3, 3, 15, 17, dtype=torch.float32)
    cost = harness._cost(config, {"pixel_values": crops})
    assert (cost.units, cost.input_bytes, cost.patches) == (2, crops.nbytes, 2 * 3 * 3 * 2)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_real_splits_and_warm_reuse(family):
    report = harness.benchmark_vision_budget(family, length=61, steps=2, repeats=1)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.vision_budget.v1" and report["synthetic"]
    assert report["device"] == "cpu" and report["gpu"] is None and report["dtype"] == "torch.float32"
    assert report["images"] == report["unique_images"] == 4
    assert report["edit_markers"]["cold"] != report["edit_markers"]["warm"]
    assert report["media_start"] == 62 and report["family"] == family
    pixtral = family in ("mistral3", "ministral3_vl")
    masked = family in ("smolvlm", "idefics3")
    h, w = (8, 32) if pixtral else (8, 16) if masked else (16, 32)
    assert report["image_shapes"] == [[3, h, w], [3, w, h]] * 2

    # Price each fixture independently of both the planner and harness.
    units = 12 if family in ("internvl", "llama4") else 4
    size, patches = 3 * 16**2 * 4, 16
    if masked:
        size += 16**2
    elif family == "llava_next":
        size, patches = 3 * size, 3 * patches
    elif family in ("qwen3_vl", "qwen2_5_vl"):
        size, patches = 32 * 96 * 4, 32
    assert (report["projection_units"], report["unit_input_bytes"], report["unit_patches"]) == (
        units, size, patches,
    )
    assert 0 < report["logprob_atol"] <= 1e-5
    assert all(0 <= error <= report["logprob_atol"] for error in report["max_logprob_error"].values())
    methods = report["measurements"]
    assert list(methods) == ["count_only", "capped"]
    reference, = methods["count_only"]["samples"]
    for name, method in methods.items():
        capped = name == "capped"
        assert method["decode_backend"] == "paged" and method["share_prefix_pages"]
        assert method["batch_vision"] and method["plan_on_cpu"] and method["direct_suffix"]
        assert method["max_vision_batch_images"] == units
        assert method["max_vision_batch_bytes"] == (2 * size if capped else None)
        assert method["max_vision_batch_patches"] == (2 * patches if capped else None)
        pair, = method["samples"]
        cold, warm = pair["cold"], pair["warm"]
        multiplier = 4 if pixtral and not capped else 1
        peak = 2 if capped else units
        assert cold["work_info"] == warm["work_info"] == {
            "images": units, "batches": units // peak, "peak_images": peak,
            "input_bytes": units * size * multiplier, "patches": units * patches * multiplier,
            "padding_bytes": units * size * (multiplier - 1),
            "padding_patches": units * patches * (multiplier - 1),
            "peak_input_bytes": peak * size * multiplier, "peak_patches": peak * patches * multiplier,
        }
        assert cold["vision"]["misses"] == cold["vision"]["images"] == units
        assert cold["vision"]["coalesced"] == cold["vision"]["hits"] == 0
        assert warm["vision"] == {**cold["vision"], "hits": units}
        assert warm["pages"]["direct_hits"] == warm["pages"]["partial_hits"] == 1
        for phase, matched in (("cold", 0), ("warm", 56)):
            result = pair[phase]
            assert result["matched_tokens"] == matched
            assert result["computed_tokens"] == report["prompt_tokens"] - matched
            assert len(result["tokens"]) == len(result["logprobs"]) == 3
            assert result["tokens"] == reference[phase]["tokens"]
            assert all(math.isfinite(score) for score in result["logprobs"])
            assert result["logprobs"] == pytest.approx(reference[phase]["logprobs"], abs=1e-5, rel=0)
            assert 0 <= result["first_step_ms"] <= result["elapsed_ms"]
            assert result["baseline_bytes"] is result["first_incremental_peak_bytes"] is None
            assert method["peak_first_incremental_bytes"][phase] is None


def test_fresh_paired_engines_and_distinct_images(monkeypatch):
    runs = []

    class Observed(harness.ContinuousBatcher):
        def __init__(self, model, limits, **options):
            super().__init__(model, limits, **options)
            self.options, self.rows = options, []
            runs.append(self)

        def submit(self, name, row, **kwargs):
            self.rows.append(row)
            return super().submit(name, row, **kwargs)

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    state = torch.get_rng_state()
    report = harness.benchmark_vision_budget(length=21, steps=1, repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [r.options["max_vision_batch_patches"] for r in runs] == [None, 32, None, 32, 32, None]
    for run in runs:
        assert run.model is runs[0].model and run.limits == runs[0].limits
        cold, warm = run.rows
        assert cold[0][:-1] == warm[0][:-1] and cold[0][-1] != warm[0][-1]
        images = [x for row in run.rows for x in row if isinstance(x, torch.Tensor)]
        assert len({x.data_ptr() for x in images}) == 8
        for i, image in enumerate(images[:4]):
            assert torch.equal(image, images[i + 4])
            assert torch.equal(image, runs[0].rows[0][1 + 2 * i])
            assert all(not torch.equal(image, other) for other in images[:i])
    for method in report["measurements"].values():
        assert len(method["samples"]) == 2
        for phase in ("cold", "warm"):
            for key in ("first_step_ms", "elapsed_ms"):
                assert method["medians"][phase][key] == median(s[phase][key] for s in method["samples"])


@pytest.mark.parametrize("call, fault", [(3, "tokens"), (4, "nan"), (5, "matched_tokens"),
                                          (7, "logprobs"), (8, "work_info")])
def test_reject_drift_in_warmup_and_timed_replay(monkeypatch, call, fault):
    original = harness._request
    count = 0

    def corrupt(*args):
        nonlocal count
        result = original(*args)
        count += 1
        if count == call:
            if fault == "nan":
                result["logprobs"][-1] = math.nan
            elif fault == "work_info":
                result["work_info"]["batches"] += 1
            elif fault == "matched_tokens":
                result[fault] += 1
            else:
                result[fault][-1] += 1
        return result

    monkeypatch.setattr(harness, "_request", corrupt)
    with pytest.raises(AssertionError, match="tokens|log probability|tower work"):
        harness.benchmark_vision_budget(length=14, steps=1, repeats=1)


def test_cli_strict_json_and_exclusive_output(tmp_path, capsys, monkeypatch):
    path = tmp_path / "vision.json"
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
    monkeypatch.setattr(harness, "benchmark_vision_budget", lambda **kwargs: {"score": math.nan})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
