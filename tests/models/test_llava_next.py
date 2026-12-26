"""Offline tests of the Vicuna v1.6 profiles, AnyRes packing and cache boundaries.

https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/config.json
https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf/blob/745cfbdb14dfeff9bcc6eb731937102e88ea3024/config.json
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai.generation import MultimodalPrefixCache
from coai.harness.live import benchmark_live
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.llava_next import (
    LlavaNextConfig, LlavaNextForConditionalGeneration, LlavaNextModel, LlavaNextProcessor,
)
from coai.models.vision_language.llava_next.anyres import image_layout
from coai.models.vision_language.llava_next.modeling_llava_next import merge_features


@pytest.mark.parametrize("name,depth,width,mlp,keys,total", [
    ("7b", 32, 4096, 11008, 687, 7_063_431_168),
    ("13b", 40, 5120, 13824, 759, 13_351_499_776),
])
def test_released_geometry_on_meta(name, depth, width, mlp, keys, total):
    config = LlavaNextConfig.released(name)
    text, vision = config.text_config, config.vision_config
    assert config.model_type == "llava_next"
    assert config.image_grid_pinpoints == ((336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008))
    assert (config.image_token_id, config.vocab_size, config.image_seq_length) == (32000, 32064, 576)
    assert config.pad_token_id == text.pad_token_id == 0
    assert (text.bos_token_id, text.eos_token_id, text.max_position_embeddings) == (1, 2, 4096)
    assert text.num_hidden_layers == text.num_attention_heads == text.num_key_value_heads == depth
    assert (text.hidden_size, text.intermediate_size, text.rms_norm_eps) == (width, mlp, 1e-5)
    assert (vision.image_size, vision.patch_size, vision.hidden_size, vision.num_hidden_layers) == (336, 14, 1024, 24)
    assert config.vision_feature_layer == -2 and not config.tie_word_embeddings
    assert LlavaNextConfig.from_dict(config.to_transformers_dict()) == config
    with torch.device("meta"):
        model = LlavaNextForConditionalGeneration(config)
    assert len(model.state_dict()) == keys
    assert model.model.image_newline.shape == (width,)
    assert all(p.is_meta for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == total


def test_resolution_ties_symmetric_crop_and_patch_order():
    cfg = LlavaNextConfig()
    square = image_layout(cfg, 16, 16)
    assert square.canvas == (16, 32) and square.tokens == 16 + 4 * (4 + 1)
    # Five occupied patch columns leave three spare, only one removed per side.
    assert image_layout(cfg, 16, 20).tokens == 16 + 4 * (6 + 1)
    small = replace(cfg, vision_config=replace(cfg.vision_config, image_size=4, patch_size=2),
                    image_grid_pinpoints=((4, 8),))
    tiles = torch.arange(12.).reshape(3, 4, 1)
    newline = torch.tensor([-1.], requires_grad=True)
    merged = merge_features(tiles, image_layout(small, 4, 8), newline)
    assert merged[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 8, 9, -1, 6, 7, 10, 11, -1]
    merged.sum().backward()
    assert newline.grad.item() == 2


@pytest.fixture
def stack():
    torch.manual_seed(17)
    cfg = LlavaNextConfig()
    return (LlavaNextForConditionalGeneration(cfg).eval(), LlavaNextProcessor(cfg),
            torch.randn(3, 11, 28), torch.randn(3, 35, 30))


def test_mixed_supervision_tiles_and_projected_replay(stack):
    model, processor, a, b = stack
    frames = torch.stack([a, -a]).requires_grad_()
    batch = processor([[[1], frames, b, [9]], [[1, 3]]], answers=[[6, 2], [5]])
    assert batch["image_sizes"].tolist() == [[11, 28], [11, 28], [35, 30]]
    assert batch["pixel_values"].shape == (3, 5, 3, 16, 16)
    assert batch["input_ids"].eq(model.config.image_token_id).sum(1).tolist() == [52 + 52 + 72, 0]
    labels = batch.pop("labels")
    assert labels[labels != -100].tolist() == [6, 2, 5]
    with torch.no_grad():
        output = model.inspect(**batch)
        expected = F.cross_entropy(output.logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        replay = dict(batch)
        padded = replay.pop("pixel_values").clone()
        padded[:2, 3:] = float("nan")
        flat = torch.cat([padded[0, :3], padded[1, :3], padded[2]])
        blocks = model.get_image_features(flat, batch["image_sizes"])
        torch.testing.assert_close(output.image_hidden_states, torch.cat(blocks))
        for extra in (dict(pixel_values=padded), dict(pixel_values=flat), dict(image_hidden_states=blocks),
                      dict(image_hidden_states=output.image_hidden_states)):
            torch.testing.assert_close(model(**replay, **extra), output.logits)
    loss = model.train().loss(**batch, labels=labels, vocab_chunk_size=19, token_chunk_size=2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert frames.grad.isfinite().all() and frames.grad.flatten(1).norm(dim=1).gt(0).all()
    for parameter in (model.model.image_newline, model.multi_modal_projector.linear_1.weight,
                      model.vision_tower.vision_model.embeddings.patch_embedding.weight, model.embedding.weight):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0


@torch.no_grad()
def test_prefill_decode_and_branches_do_not_replay_clip(stack):
    model, processor, a, b = stack
    prompt = processor([[[1], a, [9], b], [[1], b, [7]], [[1, 4]]])
    choices = torch.randint(3, 119, (3, 2, 4))
    visits = []
    with model.vision_tower.register_forward_hook(lambda m, args, out: visits.append(len(out))):
        _, cache = model.prefill(**prompt)
        snapshot = cache.kv.layers[0]["key"].clone()
        logits = model.branch_logits(choices, cache, tile_size=2)
        order = torch.tensor([2, 0, 0])
        decoded, updated = model.decode(choices[order, 0], cache.select(order))
        torch.testing.assert_close(decoded, logits[order, 0], atol=1e-6, rtol=1e-5)
        assert updated.length == cache.length + 4
        assert torch.equal(snapshot, cache.kv.layers[0]["key"])
        with pytest.raises(ValueError, match="text only"):
            model.decode(torch.full((3, 1), model.config.image_token_id), cache)
    assert visits == [3 + 5 + 5]
    assert MultimodalHarness(model).verify(prompt, choices).passed


@pytest.mark.parametrize("feature_bytes", [0, 1 << 18])
@torch.no_grad()
def test_prefix_content_geometry_and_atomic_images(stack, feature_bytes):
    model, processor, a, b = stack
    cache = MultimodalPrefixCache(model, block_size=2, max_bytes=2 << 20, max_feature_bytes=feature_bytes)

    def run(prompt, namespace="session"):
        result = cache.prefill(prompt, namespace=namespace)
        torch.testing.assert_close(result.logits, model.prefill(**prompt)[0], atol=1e-6, rtol=1e-5)
        return result.usage

    pair = processor([[[1, 3], a, b, [4]]])
    assert run(pair).matched_images == (0,)
    pair["pixel_values"][0, 3:] = 11
    assert run(pair).matched_images == (2,)
    assert run(pair, "other").matched_images == (0,)
    changed = run(processor([[[1, 3], a, -b, [4]]]))
    assert changed.matched_images == (1,)
    swapped = run(processor([[[1, 3], b, a, [4]]]))
    assert swapped.matched_images == (0,)
    if feature_bytes:
        assert changed.projected_misses == 1 and swapped.projected_hits == 2

    # Hold every pixel and marker constant and change only original size metadata.
    single = processor([[[1], torch.zeros(3, 16, 16), [4]]])
    run(single)
    altered = run(dict(single, image_sizes=torch.tensor([[16, 17]])))
    assert altered.matched_images == (0,)
    if feature_bytes:
        assert altered.projected_misses == 1

    mixed = processor([[[1, 3], a, b, [4]], [[1], b], [[1, 9]]])
    direct = model.generate(**mixed, max_new_tokens=4, eos_token_id=[])
    cached = model.generate(**mixed, max_new_tokens=4, eos_token_id=[], prefix_cache=cache, namespace="session")
    assert torch.equal(cached, direct)
    assert not cached[:, -4:].eq(model.config.image_token_id).any()


def test_reject_invalid_spans_and_incomplete_geometry(stack):
    model, processor, a, _ = stack
    marker = model.config.image_token_id
    prompt = processor([[a]])
    pixels, sizes = prompt["pixel_values"], prompt["image_sizes"]
    ids = prompt["input_ids"]
    split = torch.cat((ids[:, :7], torch.tensor([[1]]), ids[:, 7:]), 1)
    for bad in (ids.view(2, -1), split):
        with pytest.raises(ValueError, match="contiguous"):
            model(bad, pixels, image_sizes=sizes)
    with pytest.raises(ValueError, match="marker count"):
        model(ids, pixels, image_sizes=torch.tensor([[16, 16]]))
    with pytest.raises(ValueError, match="image_sizes"):
        model(ids, pixels)
    with pytest.raises(ValueError, match="enough tiles"):
        model(ids, pixels[:, :2], image_sizes=sizes)
    with pytest.raises(ValueError, match="masked"):
        model(ids, pixels, image_sizes=sizes, attention_mask=ids != marker)
    with pytest.raises(ValueError, match="visual markers"):
        processor([[[1, marker]]])
    with pytest.raises(ValueError, match="whole grid"):
        replace(model.config, image_grid_pinpoints=[[15, 32]])
    with pytest.raises(ValueError, match="class token"):
        replace(model.config, vision_feature_select_strategy="full")


@torch.no_grad()
def test_checkpoint_layouts_and_base_model(stack, tmp_path):
    model, processor, a, b = stack
    prompt = processor([[[1], a, [8], b]])
    expected = model(**prompt)
    model.save_pretrained(tmp_path)
    restored = LlavaNextForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.config == model.config
    torch.testing.assert_close(restored(**prompt), expected)
    base = LlavaNextModel.from_state_dict(model.config, model.model.state_dict())
    torch.testing.assert_close(model.lm_head(base(**prompt)), expected)
    legacy = {}
    for key, value in model.state_dict().items():
        if key.startswith("model.language_model."):
            key = key.replace("model.language_model.", "language_model.model.")
        elif key.startswith("lm_head."):
            key = "language_model." + key
        else:
            key = key.removeprefix("model.")
        legacy[key] = value
    old = LlavaNextForConditionalGeneration.from_state_dict(model.config, legacy)
    torch.testing.assert_close(old(**prompt), expected)
    with pytest.raises(ValueError, match="Duplicate"):
        LlavaNextForConditionalGeneration.from_state_dict(
            model.config, dict(legacy, **{"model.image_newline": legacy["image_newline"]}),
        )


@torch.no_grad()
def test_later_image_cannot_affect_earlier_states(stack):
    model, processor, a, b = stack
    prompt = processor([[[1], a, [7], b, [8]]])
    edited = processor([[[1], a, [7], -b, [8]]])
    original, modified = model(**prompt), model(**edited)
    boundary = 1 + 52 + 1
    torch.testing.assert_close(original[:, :boundary], modified[:, :boundary], atol=0, rtol=0)
    assert (original[:, -1] - modified[:, -1]).abs().max() > 1e-5


def test_sharded_checkpointing_and_sdpa(tmp_path):
    pytest.importorskip("safetensors")
    config = LlavaNextConfig(gradient_checkpointing=True, attention_backend="sdpa",
                             tie_word_embeddings=True, vision_feature_layer=(-2, -1))
    model = LlavaNextForConditionalGeneration(config)
    batch = LlavaNextProcessor(config)([[[1], torch.randn(3, 28, 10), [3]]], answers=[[6, 2]])
    model.loss(**batch).backward()
    assert model.model.image_newline.grad.norm() > 0
    assert model.vision_tower.vision_model.embeddings.patch_embedding.weight.grad.norm() > 0
    model.eval().save_safetensors(tmp_path, max_shard_bytes=32768)
    restored = LlavaNextForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.lm_head.weight is restored.embedding.weight
    torch.testing.assert_close(restored.loss(**batch), model.loss(**batch))


def test_live_trace():
    report = benchmark_live("llava_next", repeats=1, new_tokens=3)
    assert report.matches == report.compared > 0
    assert report.reuse.matched_tokens > 0
    assert report.reuse.output == report.direct.output
