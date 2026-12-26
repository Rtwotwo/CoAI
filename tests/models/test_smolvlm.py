"""Local SmolVLM geometry, processor, training and generation contracts.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/model.safetensors
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
"""

import hashlib
import json

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.smolvlm import (
    SmolVLMConfig, SmolVLMConnector, SmolVLMForConditionalGeneration, SmolVLMModel, SmolVLMProcessor,
)


def test_release_and_legacy_config():
    cfg = SmolVLMConfig.released()
    assert cfg.model_type == "smolvlm" and cfg.image_seq_len == 64
    assert (cfg.image_token_id, cfg.pad_token_id, cfg.vocab_size) == (49190, 2, 49280)
    assert (cfg.text_config.rope_theta, cfg.text_config.max_position_embeddings) == (100000., 8192)
    assert SmolVLMConfig.from_dict(cfg.to_dict()) == cfg
    external = cfg.to_transformers_dict()
    assert external["vision_config"]["model_type"] == "smolvlm_vision"
    assert SmolVLMConfig.from_dict(external) == cfg
    external.update(model_type="idefics3", architectures=["Idefics3ForConditionalGeneration"])
    external["vision_config"].update(model_type="idefics3", use_base_siglip=True)
    external.pop("pad_token_id")
    assert SmolVLMConfig.from_dict(external) == cfg
    external["text_config"]["num_hidden_layers"] = 28
    with pytest.raises(ValueError, match="legacy"):
        SmolVLMConfig.from_dict(external)

    with torch.device("meta"):
        model = SmolVLMForConditionalGeneration(cfg)
    shapes = {name: list(t.shape) for name, t in model.state_dict().items()}
    assert len(shapes) == 471 and sum(p.numel() for p in model.parameters()) == 256484928
    assert shapes["model.connector.modality_projection.proj.weight"] == [576, 12288]
    assert shapes["model.text_model.layers.29.self_attn.k_proj.weight"] == [192, 576]
    # Reproduce from the published SafeTensors JSON header by mapping every
    # tensor name to its shape list and dropping the __metadata__ entry.
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "c95ec29041444c351dbf76e5a9eda9d140ad92bf2950caec35193cc6b61b61c2"


def test_500m_published_header_and_connector_shape():
    # Pinned source, read only the little-endian header length and JSON metadata.
    # https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/753c1752602b5e739af7a7fa6947a635051897a3/model.safetensors
    # Hash the sorted name-to-shape mapping, excluding the __metadata__ entry.
    with torch.device("meta"):
        model = SmolVLMForConditionalGeneration(SmolVLMConfig.released("500m"))
    shapes = {k: list(t.shape) for k, t in model.state_dict().items()}
    assert len(shapes) == 489
    assert shapes["model.connector.modality_projection.proj.weight"] == [960, 12288]
    assert shapes["model.text_model.layers.31.self_attn.k_proj.weight"] == [320, 960]
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "19be40ca6ea9abcd9930a515aa0242084ed4fce601190d1a5c980b232c964748"
    )


def test_connector_order_and_masked_keys():
    grid = torch.arange(8 * 8 * 2).view(8, 8, 2)
    packed = SmolVLMConnector.pixel_shuffle(grid.view(1, 64, 2), scale_factor=4)
    expected = torch.stack([grid[i:i+4, j:j+4].flatten() for i in (0, 4) for j in (0, 4)])
    torch.testing.assert_close(packed[0], expected)
    cfg = SmolVLMConfig()
    model = SmolVLMModel(cfg)
    assert model.connector.modality_projection.proj.bias is None
    patch_mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    patch_mask[:, :3, :2] = True
    result = model.vision_model(torch.randn(1, 3, 16, 16), patch_mask, output_attentions=True)
    assert result.last_hidden_state.shape == (1, 16, cfg.vision_config.hidden_size)
    for weights in result.attentions:
        assert not weights[..., ~patch_mask.flatten()].any()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))


def test_stacks_timestamps_and_training_rows():
    cfg = SmolVLMConfig()
    processor = SmolVLMProcessor(cfg)
    frames = torch.randn(2, 3, 12, 16)
    image = torch.randn(3, 16, 14)
    rows = [[[1], frames, [5], image], [[1, 0, 9]]]
    batch = processor(rows, answers=[[9, 2], [3, 2]])
    block = [cfg.image_token_id] * cfg.image_seq_len
    assert batch["input_ids"][0].tolist() == [1, *block, *block, 5, *block, 9, 2]
    assert batch["attention_mask"].sum(1).tolist() == [16, 5]
    assert batch["labels"][:, :-2].eq(-100).all()
    assert batch["labels"][:, -2:].tolist() == [[9, 2], [3, 2]]
    torch.testing.assert_close(batch["pixel_values"][0, :2, :, :12], frames)
    assert not batch["pixel_values"][1].any()
    assert batch["pixel_attention_mask"].sum((2, 3)).tolist() == [[192, 192, 224], [0, 0, 0]]
    rgb = torch.zeros(2, 3, 11, 23, dtype=torch.uint8)
    rgb[1].fill_(255)
    raw = processor([[[1], rgb]])
    assert raw["pixel_values"].shape == (1, 2, 3, 16, 16)
    assert raw["pixel_values"][0, :, 0, 0, 0].tolist() == [-1., 1.]
    # Tensor video resize preserves byte precision at both stages on CPU.
    ramp = torch.arange(3 * 11 * 23).view(1, 3, 11, 23).byte()
    reference = ramp
    for size in ((30, 64), (16, 16)):
        reference = torch.nn.functional.interpolate(
            reference, size, mode="bicubic", align_corners=False, antialias=True,
        )
    torch.testing.assert_close(processor([[ramp]])["pixel_values"][0], reference.float() / 127.5 - 1)

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            if text == "<image>":
                return [cfg.image_token_id]
            if text.startswith("\nFrame"):
                return [{"\nFrame from 00:02:": 20, "\nFrame from 01:03:": 21}[text]]
            boundary = "<fake_token_around_image>"
            assert text == boundary + "<global-img>" + "<image>" * len(block) + boundary
            return [10, 11, *block, 10]

    tagged = SmolVLMProcessor(cfg, Tokenizer())
    parts = tagged.video(frames, timestamps=[2.8, 63.1])
    ids = tagged([[[1], *parts, [7]]])["input_ids"][0]
    assert ids.tolist() == [1, 20, 10, 11, *block, 10, 21, 10, 11, *block, 10, 7]
    with pytest.raises(ValueError, match="ordered"):
        tagged.video(frames, timestamps=[2, 1])
    with pytest.raises(ValueError, match="frame stack"):
        processor([[[1], frames[:0]]])


def test_feature_alignment_and_position_checks():
    cfg = SmolVLMConfig()
    processor = SmolVLMProcessor(cfg)
    model = SmolVLMForConditionalGeneration(cfg).eval()
    frames = torch.randn(2, 3, 16, 16)
    prompt = processor([[[1], frames, [7]], [[1], frames[1], [6]]])
    ids, valid = prompt["input_ids"], prompt["attention_mask"]
    pixels = prompt["pixel_values"]
    out = model.inspect(**prompt, output_hidden_states=True, use_cache=True)
    assert out.image_hidden_states.shape == (3, 4, 64)
    torch.testing.assert_close(out.hidden_states[0][ids == cfg.image_token_id], out.image_hidden_states.flatten(0, 1))
    reused = model(ids, attention_mask=valid, image_hidden_states=out.image_hidden_states)
    torch.testing.assert_close(reused, model(**prompt))
    with pytest.raises(ValueError, match="each row"):
        model(**dict(prompt, pixel_values=pixels.flip(0)))
    with pytest.raises(ValueError, match="masked slots"):
        model(**dict(prompt, attention_mask=valid & (ids != cfg.image_token_id)))
    with pytest.raises(ValueError, match="binary"):
        model(**dict(prompt, pixel_attention_mask=prompt["pixel_attention_mask"].long() * 2))
    with pytest.raises(ValueError, match="require pixels"):
        model(ids)
    with pytest.raises(ValueError, match="aligned"):
        model(ids, image_hidden_states=out.image_hidden_states[:2])
    with pytest.raises(ValueError, match="Choose"):
        model(**prompt, image_hidden_states=out.image_hidden_states)
    with pytest.raises(ValueError, match="scale_factor"):
        SmolVLMConfig(scale_factor=3)
    with pytest.raises(ValueError, match="distinct"):
        SmolVLMConfig(image_token_id=2)

    token = torch.tensor([[8], [9]])
    cache = out.past_key_values
    with pytest.raises(ValueError, match="physical"):
        model.decode(token, cache, cache_position=torch.tensor([6]))
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(token, cache, attention_mask=torch.ones(2, 11))
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.full_like(token, cfg.image_token_id), cache)
    positions = out.position_ids + 13
    _, shifted = model.prefill(**prompt, position_ids=positions)
    assert shifted.next_position.tolist() == [23, 19]
    _, extended = model.decode(token, shifted, attention_mask=torch.tensor([[1], [0]]))
    assert extended.next_position.tolist() == [24, 19] and extended.length == 11


@pytest.mark.parametrize("feature_bytes", [0, 1 << 16])
def test_ordered_frame_prefix_and_generation(feature_bytes):
    torch.manual_seed(68)
    cfg = SmolVLMConfig()
    processor = SmolVLMProcessor(cfg)
    model = SmolVLMForConditionalGeneration(cfg).eval()
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=feature_bytes, block_size=2)
    frames = torch.randn(3, 3, 16, 16)
    prompt = processor([[[1], frames, [5]], [[1, 6, 7]]])
    cold = store.prefill(prompt, namespace="video")
    assert cold.usage.matched_images == (0, 0)
    warm = store.prefill(prompt, namespace="video")
    assert warm.usage.matched_images == (3, 0) and warm.usage.computed_tokens == 0
    mask = prompt["pixel_attention_mask"].clone()
    mask[0, 1, 8:] = False
    changed = dict(prompt, pixel_attention_mask=mask)
    result = store.prefill(changed, namespace="video")
    assert result.usage.matched_tokens == (5, 3)
    if feature_bytes:
        assert result.usage.projected_hits == result.usage.projected_misses == 1
    logits, cache = model.prefill(**changed)
    torch.testing.assert_close(result.logits, logits)
    assert torch.equal(result.cache.key_mask, cache.key_mask)
    assert torch.equal(result.cache.next_position, cache.next_position)
    generated = model.generate(**changed, max_new_tokens=3, eos_token_id=[], prefix_cache=store, namespace="video")
    calls = []
    model.train()
    with model.model.vision_model.register_forward_hook(lambda *args: calls.append(1)):
        plain = model.generate(**changed, max_new_tokens=3, eos_token_id=[])
    assert model.training and calls == [1] and torch.equal(generated, plain)
    assert not generated[:, -3:].eq(cfg.image_token_id).any()


def test_checkpointed_training_and_strict_native_load(tmp_path):
    cfg = SmolVLMConfig(tie_word_embeddings=True, gradient_checkpointing=True)
    model = SmolVLMForConditionalGeneration(cfg)
    batch = SmolVLMProcessor(cfg)([[[1], torch.randn(2, 3, 16, 16), [5]]], answers=[[12, 2]])
    loss = model.loss(**batch, vocab_chunk_size=32)
    torch.testing.assert_close(loss, model.loss(**batch))
    loss.backward()
    for weight in (model.embedding.weight, model.model.connector.modality_projection.proj.weight,
                   model.model.vision_model.embeddings.patch_embedding.weight):
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    model.save_pretrained(tmp_path)
    loaded = SmolVLMForConditionalGeneration.from_pretrained(tmp_path)
    assert loaded.config == cfg and loaded.embedding.weight is loaded.lm_head.weight
    batch.pop("labels")
    torch.testing.assert_close(model.eval()(**batch), loaded(**batch))
    state = model.state_dict()
    state.pop("model.connector.modality_projection.proj.weight")
    torch.save(state, tmp_path / "model.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        SmolVLMForConditionalGeneration.from_pretrained(tmp_path)
