"""Offline multimodal numerical parity for Transformers 4.57.3.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
"""

import pytest
import torch

from coai import Llama4Config, Llama4ForConditionalGeneration, Llama4Processor, Llama4TextConfig

hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Reference targets Transformers 4.57.3")


def pair(variant):
    """Use released attention / MoE switches at small widths with a shared random state."""
    torch.manual_seed(512)
    source = Llama4TextConfig.released(variant)
    text = Llama4TextConfig(
        pad_token_id=0, use_qk_norm=source.use_qk_norm, rope_scaling=source.rope_scaling,
        interleave_moe_layer_step=source.interleave_moe_layer_step, floor_scale=4, attention_chunk_size=5,
    )
    cfg = Llama4Config(text_config=text)
    upstream = hf.Llama4Config.from_dict(cfg.to_transformers_dict(), attn_implementation="eager")
    reference = hf.Llama4ForConditionalGeneration(upstream).eval()
    local = Llama4ForConditionalGeneration(cfg).eval()
    local.load_state_dict(reference.state_dict(), strict=True)
    return local, reference, Llama4Processor(cfg)


@pytest.mark.parametrize("variant", ["scout", "maverick", "scout-base", "maverick-base"])
def test_full_visual_training_gradients(variant):
    model, ref, processor = pair(variant)
    image = torch.randn(3, 16, 32)
    prompt = processor([[[1, 5], image, [8], image.flip(2)], [[1, 6, 4]]], answers=[[5, 2], [9, 3, 2]])
    native_pixels = prompt.pop("pixel_values").requires_grad_()
    ref_pixels = native_pixels.detach().clone().requires_grad_()
    actual = model.inspect(**prompt, pixel_values=native_pixels)
    expected = ref(**prompt, pixel_values=ref_pixels, position_ids=actual.position_ids, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.image_hidden_states, expected.image_hidden_states, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=1e-6, rtol=1e-6)
    actual.loss.backward()
    expected.loss.backward()
    assert native_pixels.grad.abs().sum() > 0
    torch.testing.assert_close(native_pixels.grad, ref_pixels.grad, atol=1e-7, rtol=3e-5)
    params = dict(ref.named_parameters())
    for name, tensor in model.named_parameters():
        assert tensor.grad is not None, name
        torch.testing.assert_close(tensor.grad, params[name].grad, atol=4e-6, rtol=5e-5,
                                   msg=lambda error: f"{name} gradient mismatch\n{error}")


@torch.no_grad()
@pytest.mark.parametrize("side", ["left", "right"])
def test_visual_prefix_and_multi_token_suffix_against_full_history(side):
    model, ref, processor = pair("scout")
    batch = processor([[[1], torch.randn(3, 16, 16), [7]], [[1, 3, 4]]], padding_side=side)
    mask = batch["attention_mask"]
    # The upstream auto-selected cache truncates chunked layers. Give
    # both models the same full-history storage to compare every key.
    external = hf.DynamicCache()
    history = None
    for inputs in (batch, {"input_ids": torch.tensor([[9, 4, 2], [6, 3, 8]])},
                   {"input_ids": torch.tensor([[2], [3]])}):
        if history is not None:
            mask = torch.cat((mask, torch.ones_like(inputs["input_ids"], dtype=torch.bool)), dim=1)
            inputs["attention_mask"] = mask
        ours = model.inspect(**inputs, past_key_values=history, use_cache=True)
        expected = ref(**inputs, position_ids=ours.position_ids, past_key_values=external, use_cache=True)
        torch.testing.assert_close(ours.logits, expected.logits, atol=3e-6, rtol=2e-5)
        history = ours.past_key_values
        assert history.length == external.get_seq_length() == mask.size(1)
        for layer, other in zip(history.kv.layers, external.layers, strict=True):
            torch.testing.assert_close(layer["key"], other.keys, atol=4e-6, rtol=2e-5)
            torch.testing.assert_close(layer["value"], other.values, atol=4e-6, rtol=2e-5)
