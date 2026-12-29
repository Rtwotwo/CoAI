"""Cross-library checks on locally initialized weights, without network access.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/aya_vision
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/cohere2
"""

import pytest
import torch

import coai

hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Pinned Transformers reference")


def _config(cls):
    if cls == "cohere":
        return coai.CohereConfig(use_qk_norm=True, query_chunk_size=3)
    return coai.Cohere2Config(sliding_window=6, query_chunk_size=3)


def _upstream(config):
    raw = config.to_transformers_dict()
    name = type(config).__name__
    cfg = getattr(hf, name).from_dict(raw)
    cfg._attn_implementation = "eager"
    head = "ForConditionalGeneration" if isinstance(config, coai.AyaVisionConfig) else "ForCausalLM"
    return getattr(hf, name.removesuffix("Config") + head)(cfg).eval()


def _compare_state(cache, reference):
    for actual, expected in zip(cache.layers, reference.layers, strict=True):
        for name, target in (("key", expected.keys), ("value", expected.values)):
            torch.testing.assert_close(actual[name], target, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("kind", ["cohere", "cohere2"])
def test_language_and_shifted_loss(kind, tmp_path):
    torch.manual_seed(321)
    config = _config(kind)
    reference = _upstream(config)
    ids = torch.randint(3, 120, (2, 19))
    labels = ids.clone()
    labels[:, :4] = -100
    reference.save_pretrained(tmp_path, max_shard_size="24KB")
    model = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    expected = reference(ids, labels=labels, use_cache=True)
    actual, cache = model.decode(ids)
    _compare_state(cache, expected.past_key_values)
    torch.testing.assert_close(actual, expected.logits, atol=3e-6, rtol=3e-5)
    loss = model.loss(ids, labels)
    torch.testing.assert_close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, atol=2e-6, rtol=5e-5)


@pytest.mark.parametrize("kind", ["cohere", "cohere2"])
@pytest.mark.parametrize("feature_layer", [-1, -2])
def test_vision_projector_cache_and_training(kind, feature_layer, tmp_path):
    torch.manual_seed(322)
    config = coai.AyaVisionConfig(text_config=_config(kind), vision_feature_layer=feature_layer,
                                  alignment_intermediate_size=48)
    reference = _upstream(config)
    reference.save_pretrained(tmp_path, max_shard_size="24KB")
    model = coai.AutoModelForImageTextToText.from_pretrained(tmp_path)
    pixels = torch.randn(2, 3, 16, 16, requires_grad=True)
    ids = torch.tensor([[1, 5] + [127] * 4 + [12] + [127] * 4 + [13, 14, 15, 16, 3, 4, 5, 6]])
    labels = ids.masked_fill(ids == 127, -100)
    expected = reference(input_ids=ids, pixel_values=pixels, labels=labels, use_cache=True)
    mine = pixels.detach().clone().requires_grad_()
    actual = model.model.inspect(ids, mine, use_cache=True)
    torch.testing.assert_close(actual.image_hidden_states, expected.image_hidden_states, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(model.lm_head(actual.last_hidden_state), expected.logits, atol=3e-6, rtol=3e-5)
    _compare_state(actual.past_key_values.kv, expected.past_key_values)
    _, prefix = model.prefill(ids[:, :12], pixels, chunk_size=3)
    tail, cache = model.decode(ids[:, 12:], prefix)
    torch.testing.assert_close(tail, expected.logits[:, 12:], atol=3e-6, rtol=3e-5)
    _compare_state(cache.kv, expected.past_key_values)
    loss = model.loss(ids, pixel_values=mine)
    torch.testing.assert_close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    torch.testing.assert_close(mine.grad, pixels.grad, atol=2e-6, rtol=5e-5)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, atol=5e-6, rtol=8e-5)
    export = tmp_path / "export"
    model.save_safetensors(export, max_shard_bytes=32000)
    loaded = hf.AyaVisionForConditionalGeneration.from_pretrained(export, local_files_only=True)
    torch.testing.assert_close(loaded(ids, pixel_values=pixels).logits, expected.logits, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("preset", ["aya_8b", "aya_32b"])
def test_dense_checkpoint_geometry(preset):
    config = getattr(coai.AyaVisionConfig, preset)()
    assert config.image_seq_length == 169
    with torch.device("meta"):
        model = coai.AutoModelForImageTextToText.from_config(config)
        reference = _upstream(config)
    actual = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    expected = {name: tuple(value.shape) for name, value in reference.state_dict().items()}
    assert actual == expected
    print(preset, len(actual), sum(p.numel() for p in model.parameters()))
