"""Check paired interventions without assuming low precision always improves a decision."""

import json
import sys

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor
from coai.harness import (
    ReplayRequest, benchmark_patch_positions, compare_patch_positions,
)
from coai.harness import bench
from coai.harness.vlm.patch_positions import _intervention


def _source():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        config = AutoConfig.for_model("smolvlm")
        model = AutoModelForImageTextToText.from_config(config)
        prompt = SmolVLMProcessor(config)([[[1], torch.rand(3, 16, 16), [9]]])
    return model, ReplayRequest(prompt, [4, 6, 2], "one")


def test_paired_outcomes_count_regressions_and_third_choices():
    def trace(winners):
        return {"requests": [{"full": winners}]}

    assert _intervention(trace([1, 1, 1, 1]), trace([1, 1, 2, 2]), trace([1, 2, 1, 3])) == {
        "recovered": 1, "introduced": 1, "changed": 3,
    }


@pytest.mark.parametrize("family", ["idefics3", "smolvlm"])
def test_repeatable_controls_and_real_cache_hits(family):
    rng = torch.get_rng_state()
    options = dict(family=family, seeds=(17,), groups=1, answer_length=3)
    got = benchmark_patch_positions(**options)
    assert torch.equal(rng, torch.get_rng_state())
    repeated = benchmark_patch_positions(**options)
    assert got == repeated
    counts = got["counts"]
    for rule in ("legacy", "clamped"):
        assert counts[rule]["positions"] == 9
        stable = counts[rule + "_fp32"]
        assert stable["changed_patch_ids"] == 0
        assert stable["full_vs_fp32"] == counts[rule]["full_vs_fp32"] - stable["recovered"] + stable["introduced"]
        assert stable["restored_tokens"] > 0 and stable["projected_hits"] > 0
    assert counts["legacy"]["changed_patch_ids"] > 0
    assert counts["clamped"]["changed_patch_ids"] == 0
    trials = got["runs"][0]["trials"]
    assert trials["legacy_reference"]["first_grid_ids"][:4] == [0, 0, 1, 2]
    assert trials["clamped_reference"]["first_grid_ids"][:4] == [0, 1, 2, 3]
    assert trials["legacy"]["requests"][0]["restored_tokens"] == 0


def test_private_instances_leave_original_model_and_modes_intact():
    model, row = _source()
    model.train()
    model.model.vision_model.eval()
    flags = [mod.training for mod in model.modules()]
    state = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.inference_mode():
        result = compare_patch_positions(model, [row, row], dtype="float16")
    for run in result["trials"].values():
        assert run["cache"]["hits"] == 1
        assert run["summary"]["direct_vs_stored"] == 0
    assert flags == [mod.training for mod in model.modules()]
    assert model.config.vision_config.position_bucket_policy == "legacy"
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)
    assert not model.model.vision_model.embeddings.position_embedding._forward_pre_hooks


def test_invalid_benchmarks_and_input_batches():
    model, row = _source()
    with pytest.raises(ValueError):
        compare_patch_positions(model, [])
    with pytest.raises(ValueError):
        compare_patch_positions(model.bfloat16(), [row])
    for invalid in ({"seeds": []}, {"seeds": (17, 17)}, {"family": "llama"}, {"groups": 0}):
        with pytest.raises(ValueError):
            benchmark_patch_positions(**invalid)


def test_bench_entry_point_and_artifact(tmp_path, monkeypatch, capsys):
    path = tmp_path / "positions.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "patch-positions", "--groups", "1", "--seeds", "19",
                                     "--output", str(path)])
    assert bench.main() == 0
    report = json.loads(path.read_text(encoding="utf8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["schema"] == "coai.patch_positions.benchmark.v1"


@torch.no_grad()
def test_default_dtype_changes_invalidate_visual_prefixes():
    from coai.generation import MultimodalPrefixCache

    model, row = _source()
    cache = MultimodalPrefixCache(model, block_size=4, max_bytes=65536, max_feature_bytes=4096)
    model.eval()
    cache.prefill(row.prompt, namespace="a")
    assert cache.prefill(row.prompt, namespace="a").usage.computed_tokens == 0
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64 if default == torch.float32 else torch.float32)
        cold = cache.prefill(row.prompt, namespace="a")
        assert cold.usage.matched_tokens == (0,) and cold.usage.projected_hits == 0
        torch.testing.assert_close(cold.logits, model.prefill(**row.prompt)[0])
    finally:
        torch.set_default_dtype(default)
