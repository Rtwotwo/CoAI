"""Offline numerical comparisons against Transformers 4.57.3.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/modeling_llava.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clip/modeling_clip.py
https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/preprocessor_config.json
"""

import pytest
import torch

from coai.models.vision_language.llava import LlavaConfig, LlavaForConditionalGeneration, LlavaProcessor


hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Reference targets Transformers 4.57.3")


def pair(selection, strategy):
    # Build the reference independently, including GQA and unequal tower widths.
    torch.manual_seed(23)
    config = hf.LlavaConfig(
        text_config=dict(model_type="llama", vocab_size=61, hidden_size=24, intermediate_size=44,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128, rms_norm_eps=1e-5),
        vision_config=dict(model_type="clip_vision_model", image_size=8, patch_size=4,
                           hidden_size=16, intermediate_size=35, num_hidden_layers=3, num_attention_heads=4),
        image_token_index=60, pad_token_id=0, vision_feature_layer=selection,
        vision_feature_select_strategy=strategy, image_seq_length=4 + (strategy == "full"),
        multimodal_projector_bias=strategy == "default",
    )
    config._attn_implementation = "eager"
    reference = hf.LlavaForConditionalGeneration(config).eval()
    native = LlavaForConditionalGeneration(LlavaConfig.from_dict(config.to_dict())).eval()
    assert native.state_dict().keys() == reference.state_dict().keys()
    native.load_state_dict(reference.state_dict(), strict=True)
    return native, reference


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("selection,strategy", [(-2, "default"), ([0, -1, -2], "full")])
def test_full_sequence_logits_loss_and_gradients(selection, strategy):
    native, reference = pair(selection, strategy)
    p = LlavaProcessor(native.config)
    a, b, c = torch.randn(3, 3, 8, 8)
    batch = p([[[1, 4], a, b, [5]], [[1], c, [3, 8]], [[1, 11, 12]]],
              answers=[[6, 7], [11], [12, 2]])
    pixels = batch.pop("pixel_values")
    x, y = pixels.clone().requires_grad_(), pixels.clone().requires_grad_()
    pos = (batch["attention_mask"].long().cumsum(1) - 1).masked_fill(~batch["attention_mask"], 1)
    expected = reference(**batch, pixel_values=y, position_ids=pos, use_cache=False)
    actual = native.inspect(**batch, pixel_values=x)
    close(actual.image_hidden_states.flatten(0, 1), expected.image_hidden_states)
    close(actual.logits, expected.logits)
    close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    close(x.grad, y.grad)
    assert x.grad.flatten(1).norm(dim=1).gt(0).all()
    native_params = dict(native.named_parameters())
    for name, parameter in reference.named_parameters():
        gradient = native_params[name].grad
        if parameter.grad is None:
            assert gradient is None, name
        else:
            close(gradient, parameter.grad)


@pytest.mark.parametrize("side", ["left", "right"])
@torch.no_grad()
def test_padded_prefill_and_chunked_kv_match_hf(side):
    native, reference = pair(-2, "default")
    processor = LlavaProcessor(native.config)
    a, b = torch.randn(2, 3, 8, 8)
    batch = processor([[[1], a, [4], b, [7]], [[1, 5], b, [3]]], padding_side=side)
    mask = batch["attention_mask"]
    position = (mask.long().cumsum(-1) - 1).masked_fill(~mask, 1)
    expected = reference(**batch, position_ids=position, use_cache=True)
    actual = native.inspect(**batch, use_cache=True)
    close(actual.logits, expected.logits)
    cache = actual.past_key_values
    next_logits, _ = native.prefill(**batch)
    last = torch.arange(mask.size(1)).masked_fill(~mask, -1).amax(1)
    close(next_logits, expected.logits[torch.arange(len(mask)), last])
    for suffix in (torch.tensor([[5, 3], [2, 6]]), torch.tensor([[8], [9]])):
        mask = torch.cat((mask, torch.ones_like(suffix, dtype=torch.bool)), 1)
        pos = mask.long().cumsum(1)[:, -suffix.size(1):] - 1
        slots = torch.arange(cache.length, mask.size(1))
        expected = reference(input_ids=suffix, attention_mask=mask, position_ids=pos,
                             cache_position=slots, past_key_values=expected.past_key_values, use_cache=True)
        logits, cache = native.decode(suffix, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
        for i, layer in enumerate(cache.kv.layers):
            key, value = expected.past_key_values[i]
            close(layer["key"], key)
            close(layer["value"], value)


def test_uint8_rgb_matches_clip_processor():
    pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    config = LlavaConfig()
    side = config.vision_config.image_size
    raw = torch.arange(3 * 19 * 28).view(3, 19, 28).to(torch.uint8)
    processor = hf.CLIPImageProcessor(size={"shortest_edge": side}, crop_size={"width": side, "height": side})
    expected = processor(images=np.asarray(raw.permute(1, 2, 0)), return_tensors="pt").pixel_values
    close(LlavaProcessor(config).preprocess(raw), expected[0])
