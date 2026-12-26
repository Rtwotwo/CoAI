"""Native InternVL processor, spatial, training and cache contracts.

https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/config.json
https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/train/dataset.py
"""

import pytest
import torch

from coai.generation.prefix import MultimodalPrefixCache
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.internvl import (
    InternVLConfig, InternVLForConditionalGeneration, InternVLModel, InternVLProcessor,
    InternVLVisionConfig, InternVLVisionModel,
)


def test_released_geometry_and_config_roundtrip():
    config = InternVLConfig.released()
    assert config.model_type == "internvl" and config.vision_config.model_type == "internvl_vision"
    assert config.image_seq_length == 256 and config.dynamic_rope
    assert config.text_config.model_type == "qwen2" and config.text_config.num_key_value_heads == 2
    assert InternVLConfig.from_dict(config.to_dict()) == config
    assert InternVLConfig.from_dict(config.to_transformers_dict()) == config
    assert InternVLProcessor(config).controls == (151665, 151666, 151667)
    with torch.device("meta"):
        model = InternVLForConditionalGeneration(config)
    assert model.vision_tower.embeddings.position_embeddings.shape == (1, 1025, 1024)
    assert model.multi_modal_projector.linear_1.weight.shape == (896, 4096)
    assert model.language_model.layers[0].self_attn.k_proj.bias.shape == (128,)
    assert model.lm_head.weight.shape == (151674, 896)


@pytest.mark.parametrize("options", [
    {"model_type": "internvl_chat"}, {"vision_config": {"image_size": [16, 32]}},
    {"vision_config": {"hidden_size": 33}}, {"vision_config": {"patch_size": 3}},
    {"text_config": {"model_type": "unknown"}}, {"image_seq_length": 5},
    {"image_token_id": 0}, {"image_token_id": 128}, {"downsample_ratio": 0.3},
    {"downsample_ratio": 1 / 3}, {"vision_feature_select_strategy": "full"},
])
def test_invalid_geometry(options):
    with pytest.raises(ValueError):
        InternVLConfig(**options)


def test_pixel_unshuffle_and_independent_vision():
    cfg = InternVLConfig()
    model = InternVLModel(cfg).eval()
    grid = torch.arange(32).reshape(1, 4, 4, 2)
    cells = model.pixel_shuffle(grid)
    assert cells.shape == (1, 2, 2, 8)
    assert cells[0, 0, 1].tolist() == [4, 5, 6, 7, 12, 13, 14, 15]
    assert cells[0, 1, 0].tolist() == [16, 17, 18, 19, 24, 25, 26, 27]
    with pytest.raises(ValueError, match="spatial"):
        model.pixel_shuffle(grid[:, :3])
    pixels = torch.randn(3, 3, 16, 16)
    pixels[1].zero_()
    features = model.get_image_features(pixels)
    assert features.shape == (3, 4, 64)
    torch.testing.assert_close(features[[2, 0]], model.get_image_features(pixels[[2, 0]]))
    tower = InternVLVisionModel(InternVLVisionConfig(use_mask_token=True))
    mask = torch.ones(3, 16, dtype=torch.bool)
    torch.testing.assert_close(tower(pixels, mask).last_hidden_state, tower(-pixels, mask).last_hidden_state)
    with pytest.raises(ValueError, match="mask token"):
        model.vision_tower(pixels, mask)


def test_dynamic_tiling_and_interleaved_supervision():
    cfg = InternVLConfig()
    processor = InternVLProcessor(cfg)
    assert processor.grid(16, 16) == (1, 1)
    assert processor.grid(32, 32) == (2, 2)
    assert processor.grid(64, 64) == (3, 3)
    assert processor.grid(32, 16) == (1, 2)
    dark, light = torch.zeros(3, 16, 16), torch.ones(3, 16, 16)
    wide = torch.cat((dark, light), 2)
    tiles = processor.tiles(wide)
    assert tiles.shape == (3, 3, 16, 16)
    torch.testing.assert_close(tiles[:2], torch.cat([processor.tiles(dark), processor.tiles(light)]))
    torch.testing.assert_close(tiles[2:], InternVLProcessor(cfg, max_patches=1).tiles(wide))
    assert InternVLProcessor(cfg, use_thumbnail=False).tiles(wide).size(0) == 2
    batch = processor([[[1], wide, [9], light], [[0, 4]]], answers=[[8, 2], [7]])
    ids = [1, 125, *([127] * 12), 126, 9, 125, *([127] * 4), 126, 8, 2]
    assert batch["input_ids"][0].tolist() == ids
    assert batch["attention_mask"].sum(1).tolist() == [len(ids), 3]
    assert batch["labels"][batch["labels"] != -100].tolist() == [8, 2, 7]
    torch.testing.assert_close(batch["pixel_values"], torch.cat((tiles, processor.tiles(light))))
    with pytest.raises(ValueError, match="ordinary"):
        processor([[[127]]])
    with pytest.raises(ValueError, match="tokenizer"):
        processor([["hello"]])
    with pytest.raises(ValueError, match="RGB"):
        processor.tiles(wide - 1)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_training_and_strict_restore(family, tmp_path):
    torch.manual_seed(41)
    config = InternVLConfig(text_config=dict(model_type=family, num_key_value_heads=2),
                            gradient_checkpointing=True, tie_word_embeddings=True)
    model = InternVLForConditionalGeneration(config)
    batch = InternVLProcessor(config)([[[1], torch.rand(3, 16, 32), [7]], [[1, 8]]],
                                      answers=[[9, 10, 2], [8, 2]])
    loss = model.loss(**batch)
    torch.testing.assert_close(loss, model.loss(**batch, vocab_chunk_size=32, token_chunk_size=2))
    loss.backward()
    for param in (model.embedding.weight, model.multi_modal_projector.linear_1.weight,
                  model.vision_tower.encoder.layer[0].attention.q_proj.weight,
                  model.vision_tower.embeddings.patch_embeddings.projection.weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    batch.pop("labels")
    model.eval().save_pretrained(tmp_path)
    loaded = InternVLForConditionalGeneration.from_pretrained(tmp_path)
    assert loaded.config == model.config and loaded.lm_head.weight is loaded.embedding.weight
    torch.testing.assert_close(loaded(**batch), model(**batch))
    model.model.save_pretrained(tmp_path / "base")
    restored = InternVLModel.from_pretrained(tmp_path / "base")
    torch.testing.assert_close(restored(**batch), model.model(**batch))
    state = model.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="tied"):
        type(model).from_state_dict(config, state)
    state.pop("lm_head.weight")
    torch.save(state, tmp_path / "model.pt")
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        type(model).from_pretrained(tmp_path)


def test_marker_alignment_and_cache_positions():
    cfg = InternVLConfig()
    model = InternVLForConditionalGeneration(cfg).eval()
    pixels = torch.randn(2, 3, 16, 16)
    mark = cfg.image_token_id
    ids = torch.tensor([[1, *([mark] * 4), 7, 0], [0, 1, *([mark] * 4), 9]])
    mask = ids.ne(0)
    features = model.get_image_features(pixels)
    expected = model(ids, pixel_values=pixels, attention_mask=mask)
    torch.testing.assert_close(model(ids, image_hidden_states=features, attention_mask=mask), expected)
    for bad in (torch.tensor([[mark] * 3 + [1, 1], [mark] * 5]),
                torch.tensor([[mark, mark, 1, mark, mark], [1] + [mark] * 4])):
        with pytest.raises(ValueError, match="contiguous"):
            model(bad, pixel_values=pixels)
    with pytest.raises(ValueError, match="require"):
        model(ids)
    with pytest.raises(ValueError, match="count"):
        model(ids, pixel_values=pixels[:1])
    with pytest.raises(ValueError, match="masked"):
        model(ids, pixel_values=pixels, attention_mask=ids.ne(mark))
    with pytest.raises(ValueError, match="Choose"):
        model(ids, pixel_values=pixels, image_hidden_states=features)
    with pytest.raises(ValueError, match="image_hidden_states"):
        model(ids, image_hidden_states=features[:, :2])
    with pytest.raises(ValueError, match="pixel_values"):
        model(ids, pixel_values=pixels[:, :, :8])

    positions = mask.long().cumsum(1) + torch.tensor([[10], [20]])
    _, cache = model.prefill(ids, pixel_values=pixels, attention_mask=mask, position_ids=positions)
    assert cache.next_position.tolist() == [17, 27]
    suffix = torch.tensor([[11, 6], [12, 0]])
    result = model.inspect(suffix, past_key_values=cache, use_cache=True, attention_mask=suffix.ne(0),
                           cache_position=torch.tensor([7, 8]))
    assert result.position_ids.tolist() == [[17, 18], [27, 1]]
    assert result.past_key_values.next_position.tolist() == [19, 28]
    assert cache.length == 7
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(suffix, cache, attention_mask=torch.ones(2, 9))
    with pytest.raises(ValueError, match="cache_position"):
        model.decode(suffix, cache, cache_position=torch.tensor([6, 7]))
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.full((2, 1), mark), cache)
    with pytest.raises(ValueError, match="different model"):
        InternVLForConditionalGeneration(cfg).decode(suffix, cache)


def test_dynamic_rope_prefix_limit_and_request_isolation():
    cfg = InternVLConfig(text_config=dict(model_type="qwen2", max_position_embeddings=8,
                                          rope_scaling=dict(rope_type="dynamic", factor=2.)))
    model = InternVLForConditionalGeneration(cfg).eval()
    store = MultimodalPrefixCache(model, max_bytes=1 << 18)
    ids = torch.arange(1, 15)[None]
    short = model(ids[:, :6])
    model.prefill(ids)
    torch.testing.assert_close(model(ids[:, :6]), short)
    with pytest.raises(ValueError, match="Dynamic RoPE"):
        store.prefill({"input_ids": ids}, namespace="test")
    cached = store.prefill({"input_ids": ids[:, :6]}, namespace="test")
    torch.testing.assert_close(cached.logits, short[:, -1])


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("budget", [0, 1 << 18])
def test_prefix_and_branch_reuse(family, budget):
    torch.manual_seed(31)
    cfg = InternVLConfig(text_config=dict(model_type=family, num_key_value_heads=2))
    model = InternVLForConditionalGeneration(cfg).eval()
    processor = InternVLProcessor(cfg)
    image = torch.rand(3, 16, 16)
    prompt = processor([[[1, 5], image, [3], image, [4]], [[1, 8]]])
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, max_feature_bytes=budget)
    seen = []
    handle = model.vision_tower.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
    first = cache.prefill(prompt, namespace="test")
    second = cache.prefill(prompt, namespace="test")
    assert second.usage.computed_tokens == 0 and second.usage.matched_images == (2, 0)
    assert seen == ([1] if budget else [2])
    if budget:
        assert first.usage.coalesced_images == 1
    changed = processor([[[1, 5], image, [6], image, [4]], [[1, 8]]])
    partial = cache.prefill(changed, namespace="test")
    assert partial.usage.matched_images == (1, 0)
    assert partial.usage.projected_hits == int(bool(budget))
    replaced = dict(changed, pixel_values=changed["pixel_values"].clone())
    replaced["pixel_values"][0, 0, 0, 0] += 1
    miss = cache.prefill(replaced, namespace="test")
    assert miss.usage.matched_images == (0, 0)
    handle.remove()
    for result, data in ((first, prompt), (partial, changed), (miss, replaced)):
        fresh, snapshot = model.prefill(**data)
        torch.testing.assert_close(result.logits, fresh)
        torch.testing.assert_close(result.cache.next_position, snapshot.next_position)
        torch.testing.assert_close(result.cache.key_mask, snapshot.key_mask)
        suffix = torch.tensor([[6], [8]])
        torch.testing.assert_close(model.decode(suffix, result.cache)[0], model.decode(suffix, snapshot)[0])

    answers = torch.tensor([[[12, 13, 14], [16, -100, -100]]]).expand(2, -1, -1)
    report = MultimodalHarness(model).verify(prompt, answers, torch.tensor([[3, 1], [3, 1]]))
    assert report.passed and report.prefix.visual_tokens == (8, 0)
    model.train()
    model.vision_tower.eval()
    generated = model.generate(**prompt, max_new_tokens=3, eos_token_id=[])
    assert model.training and not model.vision_tower.training
    hit = model.generate(**prompt, max_new_tokens=3, eos_token_id=[], prefix_cache=cache, namespace="test")
    assert torch.equal(generated, hit) and not (hit[:, -3:] == cfg.image_token_id).any()
