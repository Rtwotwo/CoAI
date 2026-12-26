"""Patch bucket rounding, native checkpoint, gradients and prefix state."""

import json

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Idefics3Processor, SmolVLMProcessor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.idefics3 import POSITION_BUCKET_POLICIES, patch_position_ids


def test_interior_boundary_semantics():
    valid = torch.ones(1, 4, 4, dtype=torch.bool)

    def row(policy, dtype):
        return patch_position_ids(valid, 4, pixel_dtype=dtype, policy=policy)[0, 0].tolist()

    assert row("legacy", torch.float32) == [0, 0, 1, 2]
    assert row("clamped", torch.float32) == [0, 1, 2, 3]
    for dtype in (torch.bfloat16, torch.float16):
        assert row("legacy", dtype) == [0, 1, 2, 3]
        assert row("legacy_fp32", dtype) == [0, 0, 1, 2]
        assert row("clamped_fp32", dtype) == [0, 1, 2, 3]


@pytest.mark.parametrize("policy", POSITION_BUCKET_POLICIES)
def test_per_view_offsets_masks_and_singletons(policy):
    mask = torch.zeros(3, 7, 11, dtype=torch.bool)
    for i, (h, w) in enumerate(((1, 1), (5, 9), (7, 11))):
        mask[i, :h, :w] = True
    ids = patch_position_ids(mask, 8, pixel_dtype=torch.bfloat16, policy=policy)
    assert ids.shape == mask.shape and ids.dtype == torch.long
    assert (ids[~mask] == 0).all()
    for i, (h, w) in enumerate(((1, 1), (5, 9), (7, 11))):
        alone = patch_position_ids(mask[i:i+1, :h, :w], 8, pixel_dtype=torch.bfloat16, policy=policy)
        torch.testing.assert_close(alone[0], ids[i, :h, :w])
    assert patch_position_ids(mask, 1, pixel_dtype=torch.float32, policy=policy).count_nonzero() == 0
    mask[2, 3, 8] = False
    with pytest.raises(ValueError, match="rectangle"):
        patch_position_ids(mask, 8, pixel_dtype=torch.float32, policy=policy)


@pytest.mark.parametrize("family,processor", [
    ("smolvlm", SmolVLMProcessor), ("idefics3", Idefics3Processor),
])
@pytest.mark.parametrize("policy", POSITION_BUCKET_POLICIES)
def test_native_model_cache_decoder_and_checkpoint(family, processor, policy, tmp_path):
    torch.manual_seed(15)
    old = AutoConfig.for_model(family)
    config = old.with_position_policy(policy)
    assert old.vision_config.position_bucket_policy == "legacy"
    assert config.vision_config.position_bucket_policy == policy
    model = AutoModelForImageTextToText.from_config(config)
    original = torch.rand(3, 12, 16)
    process = processor(config)
    rows = [[[1], original, [4, 6, 7]]]
    data = process(rows, answers=[[10, 2]])
    loss = model.loss(**data)
    loss.backward()
    grad = model.model.vision_model.embeddings.position_embedding.weight.grad
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    model.eval()
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    prompt = process(rows)
    first, cache = model.prefill(**prompt)
    cold = store.prefill(prompt, namespace="tests")
    hot = store.prefill(prompt, namespace="tests")
    torch.testing.assert_close(first, cold.logits)
    torch.testing.assert_close(first, hot.logits)
    assert hot.usage.computed_tokens == 0
    suffix = torch.tensor([[9, 11]])
    cached, final = model.decode(suffix, hot.cache)
    full = model(**process([[[1], original, [4, 6, 7, 9, 11]]]))
    torch.testing.assert_close(full[:, -2:], cached, atol=2e-6, rtol=2e-5)
    assert final.length == cache.length + 2
    model.save_pretrained(tmp_path)
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path).eval()
    assert loaded.config == config
    torch.testing.assert_close(loaded(**prompt), model(**prompt))
    # Checkpoints that predate this field must keep the old forward rule.
    path = tmp_path / "config.json"
    metadata = json.loads(path.read_text(encoding="utf8"))
    metadata["vision_config"].pop("position_bucket_policy")
    path.write_text(json.dumps(metadata), encoding="utf8")
    legacy = type(model).from_pretrained(tmp_path)
    assert legacy.config.vision_config.position_bucket_policy == "legacy"
    if policy == "clamped":
        assert not torch.equal(legacy(**prompt), loaded(**prompt))
    forced = type(model).from_pretrained(tmp_path, position_bucket_policy=policy)
    torch.testing.assert_close(forced(**prompt), model(**prompt))


def test_policy_validation_and_independent_instances():
    cfg = AutoConfig.for_model("smolvlm")
    with pytest.raises(ValueError):
        cfg.with_position_policy("unknown")
    with pytest.raises(ValueError):
        patch_position_ids(torch.zeros(1, 2, 2, dtype=torch.bool), 4, pixel_dtype=torch.float32)
    with pytest.raises(ValueError):
        patch_position_ids(torch.ones(1, 2, 2), 4, pixel_dtype=torch.float32)
    with pytest.raises(ValueError):
        patch_position_ids(torch.ones(1, 2, 2, dtype=torch.bool), 4, pixel_dtype=torch.int32)
