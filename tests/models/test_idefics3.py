"""Idefics3 input, training and cache contracts.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/idefics3
"""

import pytest
import torch

from coai.harness.multimodal import MultimodalHarness
from coai.models.auto.configuration_auto import AutoConfig
from coai.models.auto.modeling_auto import AutoModel, AutoModelForImageTextToText
from coai.models.vision_language.idefics3 import (
    Idefics3Config, Idefics3Connector, Idefics3ForConditionalGeneration, Idefics3Model,
)


def batch(cfg):
    block = [cfg.image_token_id] * cfg.image_seq_len
    ids = torch.tensor([
        [1, *block, 5, *block, 7],
        [0, 0, 0, 0, 1, *block, 8, 9],
        [1, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0],
    ])
    pixels = torch.randn(3, 2, 3, 16, 16)
    pixels[1, 0].zero_()
    pixels[2].zero_()
    mask = torch.ones(3, 2, 16, 16, dtype=torch.bool)
    mask[0, 1, 10:] = False
    return dict(input_ids=ids, attention_mask=ids.ne(0), pixel_values=pixels, pixel_attention_mask=mask)


def test_mixed_cache_and_harness():
    torch.manual_seed(16)
    cfg = AutoConfig.for_model("idefics3")
    assert cfg == Idefics3Config(model_type="idefics3")
    assert isinstance(AutoModel.from_config(cfg), Idefics3Model)
    model = AutoModelForImageTextToText.from_config(cfg)
    assert isinstance(model, Idefics3ForConditionalGeneration)
    prompt = batch(cfg)
    answers = torch.tensor([[[12, 13, 14], [16, -100, -100]]]).expand(3, -1, -1)
    report = MultimodalHarness(model, chunk_size=2).verify(prompt, answers, torch.tensor([[3, 1]] * 3))
    assert report.passed and report.prefix.visual_tokens == (8, 4, 0)
    assert report.prefix.next_positions == (11, 7, 7)
    assert model.training
    _, cache = model.prefill(**prompt)
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(torch.ones(3, 1, dtype=torch.long), cache, attention_mask=torch.ones(3, 12))
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.full((3, 1), cfg.image_token_id), cache)
    calls = []
    hook = model.model.vision_model.register_forward_hook(lambda *args: calls.append(1))
    generated = model.generate(**prompt, max_new_tokens=3, eos_token_id=[])
    hook.remove()
    assert calls == [1] and model.training and generated.shape == (3, 14)
    assert not (generated[:, -3:] == cfg.image_token_id).any()


def test_spatial_order_mask_and_feature_reuse():
    states = torch.arange(16).view(1, 16, 1)
    assert Idefics3Connector.pixel_shuffle(states).tolist() == [
        [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
    ]
    cfg = Idefics3Config()
    model = Idefics3ForConditionalGeneration(cfg).eval()
    prompt = batch(cfg)
    output = model(**prompt)
    pixels, mask = prompt.pop("pixel_values"), prompt.pop("pixel_attention_mask")
    features = model.get_image_features(pixels, mask)
    assert features.shape == (3, 4, cfg.text_config.hidden_size)
    torch.testing.assert_close(model(**prompt, image_hidden_states=features), output)
    patch_mask = torch.ones(1, 4, 4, dtype=torch.bool)
    patch_mask[:, 3] = False
    vision = model.model.vision_model(pixels[0, 1:2], patch_mask, output_attentions=True)
    for attention in vision.attentions:
        assert not attention[..., -4:].any()
    with pytest.raises(ValueError, match="each row"):
        model(**prompt, pixel_values=pixels.flip(0))
    with pytest.raises(ValueError, match="pixel_attention_mask"):
        model(**prompt, pixel_values=pixels, pixel_attention_mask=mask[:, 0])
    with pytest.raises(ValueError, match="scale_factor"):
        Idefics3Config(scale_factor=3)


def test_training_and_restore(tmp_path):
    cfg = Idefics3Config(gradient_checkpointing=True, tie_word_embeddings=True)
    model = Idefics3ForConditionalGeneration(cfg)
    prompt = batch(cfg)
    labels = torch.full_like(prompt["input_ids"], -100)
    labels[:2, -1] = torch.tensor([7, 9])
    loss = model.loss(**prompt, labels=labels)
    loss.backward()
    for param in (model.embedding.weight, model.model.connector.modality_projection.proj.weight,
                  model.model.vision_model.encoder.layers[0].self_attn.q_proj.weight):
        assert param.grad.abs().sum() > 0
    model.save_pretrained(tmp_path)
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert loaded.config == cfg and loaded.lm_head.weight is loaded.embedding.weight
    torch.testing.assert_close(model.eval()(**prompt), loaded(**prompt))
