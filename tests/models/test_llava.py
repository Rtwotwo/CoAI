"""Offline LLaVA training, cache, interleaving and checkpoint invariants.

https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json
https://huggingface.co/llava-hf/llava-1.5-13b-hf/blob/main/config.json
https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/model.safetensors.index.json
"""

from dataclasses import replace

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.llava import (
    LlavaConfig, LlavaForConditionalGeneration, LlavaModel, LlavaProcessor,
)


@pytest.mark.parametrize("size,depth,width,total", [
    ("7b", 32, 4096, 7_063_427_072),
    ("13b", 40, 5120, 13_351_494_656),
])
def test_official_meta(size, depth, width, total):
    cfg = LlavaConfig.released(size)
    assert (cfg.image_token_id, cfg.pad_token_id, cfg.vocab_size) == (32000, 32001, 32064)
    assert cfg.text_config.hidden_size == width
    assert cfg.text_config.num_hidden_layers == cfg.text_config.num_attention_heads == depth
    assert cfg.text_config.head_dim == 128 and cfg.text_config.max_position_embeddings == 4096
    assert (cfg.vision_config.image_size, cfg.vision_config.patch_size, cfg.image_seq_length) == (336, 14, 576)
    assert cfg.vision_feature_layer == -2 and cfg.vision_config.hidden_act == "quick_gelu"
    assert LlavaConfig.from_dict(cfg.to_transformers_dict()) == cfg
    with torch.device("meta"):
        model = LlavaForConditionalGeneration(cfg)
    assert model.lm_head.weight is not model.embedding.weight
    assert all(p.is_meta for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == total


@pytest.fixture
def stack():
    torch.manual_seed(42)
    cfg = LlavaConfig()
    return LlavaForConditionalGeneration(cfg).eval(), LlavaProcessor(cfg), torch.randn(3, 3, 16, 16)


def test_multiframe_training_and_feature_reuse(stack):
    model, processor, images = stack
    rows = [[[1, 5], images[:2], [6]], [[1], images[2]], [[1, 9]]]
    batch = processor(rows, answers=[[8, 2], [3], [7]])
    labels = batch.pop("labels")
    assert labels.ne(-100).sum() == 4
    assert (batch["input_ids"] == model.config.image_token_id).sum(1).tolist() == [32, 16, 0]
    assert torch.equal(batch["pixel_values"], images)
    actual = model.inspect(**batch, output_hidden_states=True, output_attentions=True)
    assert len(actual.hidden_states) == 3 and len(actual.attentions) == 2
    features = actual.image_hidden_states
    torch.testing.assert_close(features, model.get_image_features(images))
    replay = {k: v for k, v in batch.items() if k != "pixel_values"}
    torch.testing.assert_close(model(**replay, image_hidden_states=features), actual.logits)
    expected = torch.nn.functional.cross_entropy(actual.logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    model.train()
    loss = model.loss(**batch, labels=labels, vocab_chunk_size=19, token_chunk_size=2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    tower = model.vision_tower.vision_model
    for param in [tower.embeddings.patch_embedding.weight, tower.encoder.layers[1].mlp.fc1.weight,
                  model.multi_modal_projector.linear_1.weight, model.embedding.weight, model.lm_head.weight]:
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    assert tower.encoder.layers[2].mlp.fc1.weight.grad is None
    assert tower.post_layernorm.weight.grad is None


@torch.no_grad()
def test_cache_branches_positions_and_no_vision_replay(stack):
    model, processor, images = stack
    prompt = processor([[[1], images[:2], [3]], [[1], images[2], [6]]])
    visits = []
    with model.vision_tower.register_forward_hook(lambda m, a, y: visits.append(len(y))):
        first, cache = model.prefill(**prompt)
        prev = cache.kv.layers[0]["key"].clone()
        choices = torch.randint(3, 31, (2, 3, 4))
        grouped = model.branch_logits(choices, cache, tile_size=3)
        branches = model.branch_prefill(choices, cache)
        for i in range(3):
            logits, extended = model.decode(choices[:, i], cache)
            torch.testing.assert_close(grouped[:, i], logits, atol=1e-6, rtol=1e-5)
            assert extended.length == cache.length + 4
        assert branches is not None and torch.equal(prev, cache.kv.layers[0]["key"])
        rows = torch.tensor([1, 0, 0])
        reordered, _ = model.decode(choices[rows, 0], cache.select(rows))
        torch.testing.assert_close(reordered, grouped[rows, 0], atol=1e-6, rtol=1e-5)
    assert visits == [3]
    assert torch.equal(cache.next_position, prompt["attention_mask"].sum(1))
    full = dict(prompt)
    full["input_ids"] = torch.cat([prompt["input_ids"], choices[:, 0]], 1)
    full["attention_mask"] = torch.nn.functional.pad(prompt["attention_mask"], (0, 4), value=True)
    torch.testing.assert_close(model(**full)[:, -4:], grouped[:, 0], atol=1e-6, rtol=1e-5)
    assert first.shape == (2, model.config.vocab_size)
    with pytest.raises(ValueError, match="different model"):
        LlavaForConditionalGeneration(model.config).decode(choices[:, 0], cache)
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.full((2, 1), model.config.image_token_id), cache)
    with pytest.raises(ValueError, match="cached key mask"):
        model.decode(choices[:, 0], cache, attention_mask=torch.ones_like(full["attention_mask"]))


@torch.no_grad()
def test_causal_media_prefix_and_generation(stack):
    model, processor, (a, b, c) = stack
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=2**21, max_feature_bytes=2**17)

    def request(first, second):
        prompt = processor([[[1, 3], first, [4], second, [9]]])
        result = store.prefill(prompt, namespace="test")
        torch.testing.assert_close(result.logits, model.prefill(**prompt)[0], atol=1e-6, rtol=1e-5)
        return result.usage

    assert request(a, b).projected_misses == 2
    assert request(a, b).matched_images == (2,)
    partial = request(a, c)
    assert partial.matched_images == (1,) and partial.projected_misses == 1
    changed = request(b, c)
    assert changed.matched_images == (0,) and changed.projected_hits == 2
    prompt = processor([[[1, 3], a, [4], b, [9]], [[1, 5]]])
    generated = model.generate(**prompt, max_new_tokens=4, eos_token_id=[])
    model.train()
    model.vision_tower.eval()
    cached = model.generate(**prompt, max_new_tokens=4, eos_token_id=[], prefix_cache=store, namespace="test")
    assert torch.equal(generated, cached)
    assert not (generated[:, -4:] == model.config.image_token_id).any()
    assert model.training and not model.vision_tower.training


def test_reject_misaligned_images_and_conflicting_metadata(stack):
    model, processor, images = stack
    pixel = images[:1]
    marker = model.config.image_token_id
    for ids in (torch.full((2, 8), marker), torch.tensor([[marker] * 8 + [2] + [marker] * 8])):
        with pytest.raises(ValueError, match="contiguous"):
            model(ids, pixel_values=pixel)
    batch = processor([[[1], pixel, [4]]])
    with pytest.raises(ValueError, match="marker count"):
        model(batch["input_ids"])
    with pytest.raises(ValueError, match="Choose"):
        model(**batch, image_hidden_states=model.get_image_features(pixel))
    batch["attention_mask"][0, 1] = False
    with pytest.raises(ValueError, match="masked"):
        model(**batch)
    with pytest.raises(ValueError, match="selection"):
        replace(model.config, vision_feature_layer=[-5])
    with pytest.raises(ValueError):
        LlavaConfig.from_dict({"model_type": "llava_next"})


def test_native_and_original_checkpoint_keys(stack, tmp_path):
    model, processor, images = stack
    prompt = processor([[[1], images[0], [7]]])
    expected = model(**prompt)
    model.save_pretrained(tmp_path)
    loaded = LlavaForConditionalGeneration.from_pretrained(tmp_path)
    torch.testing.assert_close(loaded(**prompt), expected)
    legacy = {}
    for key, value in model.state_dict().items():
        if key.startswith("model.language_model."):
            key = key.replace("model.language_model.", "language_model.model.")
        elif key.startswith("lm_head."):
            key = "language_model." + key
        else:
            key = key.removeprefix("model.")
        legacy[key] = value
    old = LlavaForConditionalGeneration.from_state_dict(model.config, legacy)
    torch.testing.assert_close(old(**prompt), expected)
    base = LlavaModel.from_state_dict(model.config, model.model.state_dict())
    torch.testing.assert_close(model.lm_head(base(**prompt)), expected)


def test_safe_shards_weight_tying_and_sdpa(tmp_path):
    pytest.importorskip("safetensors")
    cfg = LlavaConfig(tie_word_embeddings=True, attention_backend="sdpa",
                      gradient_checkpointing=True, vision_feature_layer=(-2, -1))
    model = LlavaForConditionalGeneration(cfg)
    batch = LlavaProcessor(cfg)([[[1], torch.randn(3, 16, 16)]], answers=[[4, 2]])
    model.loss(**batch).backward()
    assert model.multi_modal_projector.linear_2.weight.grad.abs().sum() > 0
    model.eval().save_safetensors(tmp_path, max_shard_bytes=32768)
    restored = LlavaForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.lm_head.weight is restored.embedding.weight
    torch.testing.assert_close(model.loss(**batch), restored.loss(**batch))
