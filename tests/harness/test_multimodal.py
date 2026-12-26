"""Candidate ownership, prefix reuse and cache accounting in multimodal evaluation."""

import json

import pytest
import torch

from coai import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video


def fixture(device="cpu"):
    torch.manual_seed(7)
    config = Qwen3VLConfig()
    model = Qwen3VLForConditionalGeneration(config).to(device)
    processor = Qwen3VLProcessor(config)
    prompt = processor([
        [[3], torch.rand(3, 16, 24), [9]],
        [[5], Video(torch.rand(4, 3, 16, 16)), [7, 3]],
    ], device=device)
    candidates = torch.tensor([
        [[1, 3, 2], [4, 5, -100], [6, -100, -100]],
        [[9, 8, 3], [7, -100, -100], [5, 3, 1]],
    ], device=device)
    return model, prompt, candidates, candidates.ne(-100).sum(-1)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_independent_candidates_and_prefix_accounting(device):
    model, prompt, ids, sizes = fixture(device)
    model.train()
    model.model.visual.eval()
    harness = MultimodalHarness(model, chunk_size=2)
    seen = []
    handle = model.model.visual.register_forward_hook(lambda *args: seen.append(True))
    state = harness.prepare(prompt)
    assert model.training and not model.model.visual.training
    original = state.cache.kv.layers[0]["key"].clone()
    stats = state.statistics
    assert stats.visual_tokens == (6, 8)
    text = model.config.text_config
    elements = 2 * len(ids) * text.num_hidden_layers * text.num_key_value_heads * text.head_dim * stats.width
    assert stats.kv_bytes == elements * original.element_size()
    assert stats.metadata_bytes == len(ids) * (stats.width + 8)
    result = harness.score(state, ids, sizes)
    again = harness.score(state, ids.flip(1), sizes.flip(1))
    assert len(seen) == 2
    handle.remove()
    torch.testing.assert_close(result.sums.flip(1), again.sums)
    torch.testing.assert_close(state.cache.kv.layers[0]["key"], original)
    assert not result.log_probs[ids == -100].any()
    expected = harness.teacher_force(prompt, ids, sizes)
    torch.testing.assert_close(result.log_probs, expected.log_probs, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(result.best(length_normalize=True), expected.means.argmax(-1))
    report = harness.verify(prompt, ids, sizes)
    assert report.passed and report.tokens == int(sizes.sum())
    assert json.loads(json.dumps(report.to_dict()))["prefix"]["kv_bytes"] == stats.kv_bytes


def test_identical_placeholder_ids_do_not_identify_a_visual_prefix():
    model, prompt, ids, sizes = fixture()
    harness = MultimodalHarness(model)
    state = harness.prepare(prompt)
    altered = harness.prepare({**prompt, "pixel_values": prompt["pixel_values"] * -2})
    assert not torch.allclose(state.logits[0], altered.logits[0])
    torch.testing.assert_close(state.logits[1], altered.logits[1])
    with torch.no_grad():
        model.lm_head.weight.add_(1)
    with pytest.raises(ValueError, match="updated model"):
        harness.score(state, ids, sizes)


def test_noncontiguous_masks_singletons_and_invalid_inputs():
    model, prompt, ids, _ = fixture()
    harness = MultimodalHarness(model, chunk_size=1)
    # Move all left padding to the right, preserving valid token order.
    for key in ("input_ids", "attention_mask"):
        prompt[key][0] = prompt[key][0].roll(-int((~prompt["attention_mask"][0]).sum()))
    assert harness.verify(prompt, ids[:, :, :1]).passed
    assert harness.verify(prompt, ids, ids.ne(-100).sum(-1)).passed
    prefix = harness.prepare(prompt)
    with pytest.raises(ValueError, match="positive length"):
        harness.score(prefix, ids, torch.zeros_like(ids[:, :, 0]))
    with pytest.raises(ValueError, match="text vocabulary"):
        harness.score(prefix, ids)
    with pytest.raises(ValueError, match="text vocabulary"):
        harness.score(prefix, torch.full_like(ids, model.config.image_token_id))
    with pytest.raises(ValueError, match="labels"):
        harness.prepare({**prompt, "labels": prompt["input_ids"]})


def test_cli_benchmark_checks_numerics_before_timing(monkeypatch, tmp_path):
    import sys
    from coai.harness.bench import main

    path = tmp_path / "profile.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "multimodal", "--choices", "2", "--warmup", "0",
        "--repeats", "1", "--image-size", "16", "--output", str(path),
    ])
    assert main() == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["agreement"]["passed"]
    assert data["agreement"]["prefix"]["visual_tokens"] == [8]
    assert set(data["timings"]) == {
        "teacher_force", "prefill", "prefill_and_score", "reuse_only",
        "prefill_and_score_shared", "reuse_shared",
    }
    assert data["agreement"]["max_shared_log_prob_error"] < 1e-5
    assert all(row["median_ms"] > 0 for row in data["timings"].values())
    with pytest.raises(FileExistsError):
        main()


def test_shared_path_keeps_prefix_read_only_and_candidate_rows_private(monkeypatch):
    model, prompt, ids, sizes = fixture()
    model.eval()
    harness = MultimodalHarness(model, chunk_size=2)
    state = harness.prepare(prompt)
    layers = state.cache.kv.layers
    original = [x["key"].clone() for x in layers]

    def forbid_fork(*args, **kwargs):
        pytest.fail("shared scoring must not select or duplicate any cache rows")

    monkeypatch.setattr(type(state.cache.kv), "select", forbid_fork)
    shared = harness.score(state, ids, sizes, shared=True)
    expected = harness.teacher_force(prompt, ids, sizes)
    torch.testing.assert_close(shared.log_probs, expected.log_probs)
    altered = ids.clone()
    altered[:, 0] = 39
    changed = harness.score(state, altered, sizes, shared=True)
    torch.testing.assert_close(changed.log_probs[:, 1:], shared.log_probs[:, 1:])
    assert not torch.equal(changed.log_probs[:, 0], shared.log_probs[:, 0])
    for layer, before in zip(layers, original):
        torch.testing.assert_close(layer["key"], before, atol=0, rtol=0)
    with pytest.raises(ValueError, match="different model"):
        fixture()[0].eval().branch_logits(ids[:, :, :1], state.cache)
    with pytest.raises(ValueError, match="text IDs"):
        model.branch_logits(ids, state.cache)
    with pytest.raises(ValueError, match="eval mode"):
        model.train().branch_logits(ids[:, :, :1], state.cache)
