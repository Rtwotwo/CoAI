"""Bounded language attention for LLaVA, NeXT and NeXT Video.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py
"""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor


FAMILIES = ("llava", "llava_next", "llava_next_video")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def pair(family="llava_next", *, chunk=5, device="cpu", checkpoint=False):
    torch.manual_seed(73)
    dense = AutoConfig.for_model(family, attention_backend="sdpa")
    tiled = replace(dense, text_query_chunk_size=chunk, gradient_checkpointing=checkpoint)
    reference = AutoModelForImageTextToText.from_config(dense).eval().to(device)
    candidate = AutoModelForImageTextToText.from_config(tiled).eval().to(device)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


@pytest.mark.parametrize("family", FAMILIES)
def test_config_and_native_checkpoint_round_trip(family, tmp_path):
    dense, tiled = pair(family)
    assert dense.config.text_query_chunk_size is None
    for bad in (0, -2, False, 1.5, "5"):
        with pytest.raises(ValueError, match="text_query_chunk_size"):
            replace(tiled.config, text_query_chunk_size=bad)
    for bad in ("eager", "cuda"):
        with pytest.raises(ValueError, match="sdpa"):
            replace(tiled.config, attention_backend=bad)
    legacy = dense.config.to_dict()
    del legacy["text_query_chunk_size"]
    assert type(dense.config).from_dict(legacy) == dense.config
    assert type(tiled.config).from_dict(tiled.config.to_transformers_dict()) == tiled.config
    tiled.save_pretrained(tmp_path)
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path).eval()
    assert loaded.config == tiled.config
    assert all(layer.self_attn.query_chunk_size == 5 for layer in loaded.language_model.layers)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    torch.testing.assert_close(loaded(ids), dense(ids))


@torch.no_grad()
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_non_square_masks_are_lower_right_and_bounded(family, device, monkeypatch):
    """Inspect actual SDPA calls, including holes in the prefix and the partial last tile."""
    dense, tiled = pair(family, chunk=3, device=device)
    ids = torch.arange(3, 17, device=device)[None].repeat(2, 1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, [0, 1, 4, 9]] = False
    valid[1, [3, 6, 8, 11]] = False
    expected = dense.inspect(ids, attention_mask=valid, use_cache=True)
    raw = F.scaled_dot_product_attention
    seen = []

    def record(q, k, v, *, attn_mask, **kwargs):
        seen.append((q.size(2), k.size(2), attn_mask.clone()))
        return raw(q, k, v, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    start = tiled.inspect(ids[:, :7], attention_mask=valid[:, :7], use_cache=True)
    prefix = start.past_key_values
    copied = [mapping["key"].clone() for mapping in prefix.kv.layers]
    result = tiled.inspect(ids[:, 7:], past_key_values=prefix, attention_mask=valid, use_cache=True)
    actual = torch.cat([start.logits, result.logits], dim=1)
    torch.testing.assert_close(actual, expected.logits, atol=2e-5, rtol=3e-5)
    cache = result.past_key_values
    torch.testing.assert_close(cache.kv.layers, expected.past_key_values.kv.layers, atol=2e-5, rtol=3e-5)
    assert torch.equal(cache.key_mask, valid)
    assert torch.equal(cache.next_position, valid.sum(1))
    depth = tiled.config.text_config.num_hidden_layers
    for old, plane in zip(copied, prefix.kv.layers, strict=True):
        assert torch.equal(plane["key"], old)
        assert plane["key"].size(1) == tiled.config.text_config.num_key_value_heads
    geometry = [(3, 3), (3, 6), (1, 7)] * depth + [(3, 10), (3, 13), (1, 14)] * depth
    assert [(n, m) for n, m, _ in seen] == geometry
    for n, m, mask in seen:
        assert mask.shape == (2, 1, n, m)
        visible = torch.ones(n, m, device=device, dtype=torch.bool).tril(diagonal=m - n)
        allowed = visible[None] & valid[:, None, :m]
        # Fully masked queries temporarily read key zero and are cleared
        # before the output projection, also on older PyTorch releases.
        allowed[:, :, 0] |= ~allowed.any(-1)
        assert torch.equal(mask[:, 0], allowed)


def test_diagnostics_and_future_media_do_not_change_visible_text():
    reference, tiled = pair(chunk=7)
    image = torch.rand(3, 16, 32)
    processor = LlavaNextProcessor(reference.config)
    a, b = [processor([[[2, 4, 5], pixels, [8, 9]]]) for pixels in (image, 1 - image)]
    before, after = tiled(**a), tiled(**b)
    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)
    assert not torch.allclose(before[:, -1], after[:, -1])
    trace = tiled.inspect(**a, output_attentions=True)
    baseline = reference.inspect(**a, output_attentions=True)
    torch.testing.assert_close(trace.attentions, baseline.attentions)
    torch.testing.assert_close(trace.logits, before, atol=2e-5, rtol=3e-5)
    assert trace.attentions[0].shape[-2:] == (before.size(1),) * 2


@pytest.mark.parametrize("device", DEVICES)
def test_checkpointed_loss_and_gradients_through_both_tile_limits(device):
    dense, tiled = pair(chunk=11, device=device, checkpoint=True)
    prompt = LlavaNextProcessor(tiled.config)(
        [[[3], torch.rand(3, 32, 32), [7, 8]], [[3, 11]]], answers=[[4, 5, 6], [8, 9]], device=device,
    )
    pixels = prompt.pop("pixel_values")

    def compute(model, limit):
        inputs = pixels.detach().clone().requires_grad_()
        loss = model.train().loss(**prompt, pixel_values=inputs, max_tiles_per_call=limit,
                                  token_chunk_size=2, vocab_chunk_size=19)
        loss.backward()
        assert torch.isfinite(inputs.grad).all() and inputs.grad.abs().sum() > 0
        gradients = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        assert any("q_proj" in name for name in gradients)
        return loss.detach(), inputs.grad, gradients

    torch.testing.assert_close(compute(tiled, 2), compute(dense, None), atol=3e-5, rtol=3e-4)


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_rotary_autocast_preserves_cache_dtypes(device):
    dense, tiled = pair(device=device)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    ids = torch.arange(3, 21, device=device)[None]

    def predict(model):
        with torch.autocast(device_type=device, dtype=dtype):
            _, cache = model.prefill(ids[:, :9])
            return model.decode(ids[:, 9:], cache)

    gold, expected = predict(dense)
    logits, state = predict(tiled)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, gold, atol=0.005, rtol=0.02)
    torch.testing.assert_close(state.kv.layers, expected.kv.layers, atol=0.005, rtol=0.02)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_all_live_prefill_skips_bias_but_cached_padding_is_retained(family, monkeypatch):
    dense, _ = pair(family)
    ids = torch.arange(3, 15).repeat(2, 1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    raw = F.scaled_dot_product_attention
    seen = []

    def record(q, k, v, **kwargs):
        seen.append((kwargs["attn_mask"], kwargs["is_causal"]))
        return raw(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    _, state = dense.prefill(ids, attention_mask=valid)
    assert torch.equal(state.key_mask, valid)
    assert seen == [(None, True)] * dense.config.text_config.num_hidden_layers
    valid[0, 2] = False
    _, state = dense.prefill(ids, attention_mask=valid)
    seen.clear()
    _, continued = dense.decode(ids[:, :4], state)
    assert torch.equal(continued.key_mask[:, :12], valid)
    assert seen
    for mask, causal in seen:
        assert not causal and mask.shape == (2, 1, 4, 16)
        assert not mask[0, 0, :, 2].any()
        assert mask[1, 0, :, :12].all()
        assert torch.equal(mask[1, 0, :, 12:], torch.ones(4, 4, dtype=torch.bool).tril())
