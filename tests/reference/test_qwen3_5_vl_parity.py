"""Offline dense Qwen3.5 parity with randomly initialized Transformers 5.5.4 weights.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py
"""

import pytest
import torch


@pytest.fixture
def tiny_pair():
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "5.5.4":
        pytest.skip("Use the isolated Transformers 5.5.4 target in docs/qwen3_5_parity.md")

    from coai.models.vision_language.qwen3_5_vl import (
        Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor, Video,
    )

    torch.manual_seed(350)
    config = hf.Qwen3_5Config(
        text_config=dict(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, max_position_embeddings=4096,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=12,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=0.5,
                                 mrope_interleaved=True, mrope_section=[2, 1, 1]),
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=64,
            patch_size=4, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64,
        ),
        image_token_id=124, video_token_id=125, vision_start_token_id=126, vision_end_token_id=127,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    ref = hf.Qwen3_5ForConditionalGeneration(config).eval()
    local = Qwen3_5Config.from_dict(dict(config.to_dict(), attention_backend="eager"))
    exported = hf.Qwen3_5Config.from_dict(local.to_transformers_dict())
    assert exported.text_config.layer_types == config.text_config.layer_types
    assert exported.vision_config.depth == config.vision_config.depth
    model = Qwen3_5ForConditionalGeneration(local).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight

    # Equal token counts, opposite media order and different rotary cursors.
    rows = [
        [[5], torch.randn(3, 16, 24), [8, 7], Video(torch.randn(4, 3, 16, 16), [[3], [4, 9]]), [12]],
        [[6, 9], Video(torch.randn(4, 3, 8, 32), [[14, 2], [13]]), [11], torch.randn(3, 24, 16), [3]],
    ]
    batch = Qwen3_5Processor(local)(rows, return_mm_token_type_ids=True)
    batch["pixel_values"].requires_grad_()
    batch["pixel_values_videos"].requires_grad_()
    return model, ref, batch


@torch.no_grad()
def test_merged_image_and_video_features(tiny_pair):
    model, ref, batch = tiny_pair
    for pixels, grid in (("pixel_values", "image_grid_thw"), ("pixel_values_videos", "video_grid_thw")):
        actual = model.model.visual(batch[pixels], batch[grid]).embeddings
        expected = ref.model.visual(batch[pixels], grid_thw=batch[grid]).pooler_output
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def check_logits_and_gradients(model, ref, batch, logits, expected):
    torch.testing.assert_close(logits, expected, atol=3e-6, rtol=3e-5)
    direction = torch.randn_like(logits) / (logits.size(0) * logits.size(1))
    pixels = {key: batch[key] for key in ("pixel_values", "pixel_values_videos")}

    def gradients(module, scores):
        targets = dict(module.named_parameters(), **pixels)
        grads = torch.autograd.grad((scores * direction).sum(), tuple(targets.values()))
        return dict(zip(targets, grads, strict=True))

    torch.testing.assert_close(gradients(model, logits), gradients(ref, expected), atol=2e-6, rtol=1e-4)


def test_positions_hidden_logits_and_gradients(tiny_pair):
    model, ref, batch = tiny_pair
    positions, delta = ref.model.get_rope_index(**batch)
    actual = model.model.inspect(**batch, output_hidden_states=True)
    expected = ref(**batch, use_cache=False, output_hidden_states=True)
    torch.testing.assert_close(actual.position_ids, positions)
    torch.testing.assert_close(actual.next_position, batch["attention_mask"].sum(1) + delta[:, 0])
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, atol=1e-5, rtol=3e-5)
    check_logits_and_gradients(model, ref, batch, model.lm_head(actual.last_hidden_state), expected.logits)


def test_gradients_through_cached_decode(tiny_pair):
    model, ref, batch = tiny_pair
    tokens = torch.tensor([[10], [11]])
    prefix = model.model.inspect(**batch, use_cache=True)
    logits = model(tokens, past_key_values=prefix.past_key_values)
    # HF updates recurrent states in place. Preserve the prefix tensors needed for backward.
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        upstream = ref(**batch, use_cache=True)
        expected = ref(input_ids=tokens, past_key_values=upstream.past_key_values, use_cache=True)
        check_logits_and_gradients(model, ref, batch, logits, expected.logits)


def check_cache(cache, expected, mask):
    assert cache.length == expected.past_key_values.get_seq_length() == mask.size(1)
    torch.testing.assert_close(cache.key_mask, mask)
    torch.testing.assert_close(cache.next_position, mask.sum(1) + expected.rope_deltas[:, 0])
    for actual, layer in zip(cache.kv.layers, expected.past_key_values.layers, strict=True):
        if hasattr(layer, "recurrent_states"):
            # HF keeps the full kernel window. CoAI retains the history needed for the next step.
            state = {"memory": layer.recurrent_states, "conv": layer.conv_states[..., 1:]}
        else:
            state = {"key": layer.keys, "value": layer.values}
        torch.testing.assert_close(actual, state, atol=5e-6, rtol=3e-5)


@torch.no_grad()
def test_prefill_and_cached_decode(tiny_pair):
    model, ref, batch = tiny_pair
    # Exercise inferred modality IDs locally. Transformers requires explicit IDs on prefill.
    prompt = {k: v for k, v in batch.items() if k != "mm_token_type_ids"}
    logits, cache = model.prefill(**prompt)
    expected = ref(**batch, use_cache=True)
    mask = batch["attention_mask"]
    torch.testing.assert_close(logits, expected.logits[:, -1], atol=3e-6, rtol=3e-5)
    check_cache(cache, expected, mask)

    order = torch.tensor([1, 0, 1])
    for tokens in (torch.tensor([[10], [11]]), torch.tensor([[16], [17]])):
        # With no padding, HF derives the new token's position from cache length and rope_deltas.
        expected = ref(input_ids=tokens, past_key_values=expected.past_key_values, use_cache=True)
        branch, _ = model.decode(tokens[order], cache.select(order))
        torch.testing.assert_close(branch, expected.logits[order], atol=3e-6, rtol=3e-5)
        logits, cache = model.decode(tokens, cache)
        torch.testing.assert_close(logits, expected.logits, atol=3e-6, rtol=3e-5)
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), dim=1)
        check_cache(cache, expected, mask)
