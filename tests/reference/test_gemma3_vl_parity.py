"""Offline Gemma 3 numerical comparisons with Transformers 4.57.3.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/gemma3
Use the exact same nonzero projector on both sides. A zero-initialized
projection makes an apparent agreement possible without any image signal.
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoModelForImageTextToText, Gemma3Config, Gemma3ForConditionalGeneration, Gemma3Processor


def reference(config, local):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3" or tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        pytest.skip("Image mask customization requires PyTorch >= 2.6 with Transformers 4.57.3")
    upstream = hf.Gemma3Config.from_dict(config.to_transformers_dict())
    upstream._attn_implementation = config.attention_backend
    model = hf.Gemma3ForConditionalGeneration(upstream)
    model.load_state_dict(local.state_dict(), strict=True)
    return model.eval()


def batch(config):
    pixels = torch.randn(3, 16, 16)
    return Gemma3Processor(config)(
        [[[2, 3], pixels, [5, 6, 7], -pixels, [4, 5, 6]]], answers=[[11, 12, 1]]
    )


def compare_cache(external, local):
    for upstream, layer in zip(external.layers, local.kv.layers, strict=True):
        for a, b in ((upstream.keys, layer["key"]), (upstream.values, layer["value"])):
            torch.testing.assert_close(a, b, atol=4e-6, rtol=1e-5)


@pytest.mark.parametrize("backend", ("eager", "sdpa"))
def test_image_text_parameters_loss_and_cache(backend):
    torch.manual_seed(173)
    cfg = Gemma3Config()
    cfg = replace(cfg, text_config=replace(cfg.text_config, attention_backend=backend))
    local = Gemma3ForConditionalGeneration(cfg).eval()
    external = reference(cfg, local)
    data = batch(cfg)
    labels = data.pop("labels")
    expected = external(**data, use_cache=True, labels=labels)
    actual = local.inspect(**data, use_cache=True)
    assert actual.image_hidden_states.abs().max() > 0
    torch.testing.assert_close(actual.image_hidden_states, expected.image_hidden_states)
    torch.testing.assert_close(local.lm_head(actual.last_hidden_state), expected.logits)
    compare_cache(expected.past_key_values, actual.past_key_values)

    loss = local.loss(**data, labels=labels, token_chunk_size=2, vocab_chunk_size=23)
    torch.testing.assert_close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    for name, weight in local.named_parameters():
        target = external.get_parameter(name)
        assert weight.grad is not None and target.grad is not None, name
        torch.testing.assert_close(weight.grad, target.grad, atol=4e-6, rtol=2e-5)

    with torch.no_grad():
        past = actual.past_key_values
        for ids in ([[11, 24, 3]], [[20]], [[18] * 18]):
            suffix = torch.tensor(ids)
            expected = external(input_ids=suffix, past_key_values=expected.past_key_values, use_cache=True)
            logits, past = local.decode(suffix, past)
            torch.testing.assert_close(logits, expected.logits, atol=5e-6, rtol=1e-5)
            compare_cache(expected.past_key_values, past)


def test_sharded_exchange(tmp_path):
    pytest.importorskip("safetensors")
    cfg = Gemma3Config()
    local = Gemma3ForConditionalGeneration(cfg).eval()
    upstream = reference(cfg, local)
    data = batch(cfg)
    del data["labels"]
    local.save_safetensors(tmp_path / "out", max_shard_bytes=131072)
    restored = type(upstream).from_pretrained(
        tmp_path / "out", attn_implementation="sdpa", local_files_only=True,
    )
    torch.testing.assert_close(restored(**data, use_cache=False).logits, local(**data))
    upstream.save_pretrained(tmp_path / "in", max_shard_size="120KB", safe_serialization=True)
    recovered = AutoModelForImageTextToText.from_pretrained(tmp_path / "in")
    torch.testing.assert_close(recovered(**data), local(**data))
    assert recovered.lm_head.weight is recovered.embedding.weight
