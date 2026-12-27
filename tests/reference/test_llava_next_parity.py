"""CPU comparisons with the installed Transformers 4.57.3 LLaVA-NeXT.

https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/image_processing_llava_next.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
"""

import pytest
import torch

from coai.models.vision_language.llava_next import (
    LlavaNextConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor,
)


hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Reference targets Transformers 4.57.3")
GRID = [[8, 16], [16, 8], [16, 16], [24, 8], [8, 24]]


def pair(selection=-2, *, text_query_chunk_size=None):
    torch.manual_seed(13)
    config = hf.LlavaNextConfig(
        vision_config=dict(model_type="clip_vision_model", image_size=8, patch_size=2, hidden_size=16,
                           intermediate_size=37, num_hidden_layers=3, num_attention_heads=4),
        text_config=dict(model_type="llama", vocab_size=79, hidden_size=24, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         pad_token_id=0, max_position_embeddings=512, rms_norm_eps=1e-5),
        image_grid_pinpoints=GRID, image_token_index=78, pad_token_id=0, image_seq_length=16,
        vision_feature_layer=selection, vision_feature_select_strategy="default",
    )
    config._attn_implementation = "eager"
    reference = hf.LlavaNextForConditionalGeneration(config).eval()
    native_config = config.to_dict()
    if text_query_chunk_size is not None:
        native_config.update(attention_backend="sdpa", text_query_chunk_size=text_query_chunk_size)
    native = LlavaNextForConditionalGeneration(LlavaNextConfig.from_dict(native_config)).eval()
    assert native.state_dict().keys() == reference.state_dict().keys()
    native.load_state_dict(reference.state_dict(), strict=True)
    return native, reference


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_rgb_tiles_and_marker_counts_against_upstream():
    pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    native, reference = pair()
    frames = [torch.arange(3 * h * w).reshape(3, h, w).to(torch.uint8)
              for h, w in [(7, 14), (17, 11), (24, 7), (10, 26), (14, 7)]]
    images = [np.asarray(image.permute(1, 2, 0)) for image in frames]
    processor = hf.LlavaNextImageProcessor(
        image_grid_pinpoints=GRID, size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8},
    )
    upstream = processor(images=images, return_tensors="pt")
    batch = LlavaNextProcessor(native.config)([[[1], image, [2]] for image in frames])
    assert torch.equal(batch["image_sizes"], upstream.image_sizes)
    close(batch["pixel_values"], upstream.pixel_values)
    matrices = reference.get_image_features(upstream.pixel_values, upstream.image_sizes)
    counts = batch["input_ids"].eq(native.config.image_token_id).sum(1)
    assert counts.tolist() == [len(x) for x in matrices]


@pytest.mark.parametrize("selection", [-2, [0, -1, -2]])
@pytest.mark.parametrize("limit", [None, 1, 4])
def test_merged_image_logits_and_gradients(selection, limit):
    native, reference = pair(selection)
    a, b, c = torch.randn(3, 7, 14), torch.randn(3, 17, 11), torch.randn(3, 24, 7)
    rows = [[[1], a, b, [4]], [[1, 8], c, [7]], [[1, 3]]]
    batch = LlavaNextProcessor(native.config)(rows, answers=[[6, 2], [4, 5], [8]])
    pixels = batch.pop("pixel_values")
    x, y = pixels.clone().requires_grad_(), pixels.clone().requires_grad_()
    mask = batch["attention_mask"]
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    expected = reference(**batch, pixel_values=y, position_ids=positions, use_cache=False)
    actual = native.inspect(**batch, pixel_values=x, max_tiles_per_call=limit)
    close(actual.image_hidden_states, expected.image_hidden_states)
    close(actual.logits, expected.logits)
    close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    close(x.grad, y.grad)
    assert x.grad[0, 3:].count_nonzero() == 0
    assert x.grad[:, 0].flatten(1).norm(dim=1).gt(0).all()
    assert native.model.image_newline.grad.abs().sum() > 0
    params = dict(native.named_parameters())
    for name, parameter in reference.named_parameters():
        if parameter.grad is None:
            assert params[name].grad is None, name
        else:
            close(params[name].grad, parameter.grad)


@pytest.mark.parametrize("padding_side", ["left", "right"])
@torch.no_grad()
@pytest.mark.parametrize("limit", [None, 2, 5])
def test_cached_suffix_logits_and_every_key_value(padding_side, limit):
    native, reference = pair()
    a, b = torch.randn(3, 19, 32), torch.randn(3, 28, 9)
    batch = LlavaNextProcessor(native.config)(
        [[[1], a, [7], b, [4]], [[1, 6], b, [3]]], padding_side=padding_side,
    )
    mask = batch["attention_mask"]
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    expected = reference(**batch, position_ids=positions, use_cache=True)
    first, cache = native.prefill(**batch, max_tiles_per_call=limit)
    last = torch.arange(mask.size(1)).masked_fill(~mask, -1).amax(1)
    close(first, expected.logits[torch.arange(len(mask)), last])

    def check_kv(snapshot, past):
        for i, layer in enumerate(snapshot.kv.layers):
            key, value = past[i]
            close(layer["key"], key)
            close(layer["value"], value)

    check_kv(cache, expected.past_key_values)
    for tokens in (torch.tensor([[8, 5], [4, 3]]), torch.tensor([[2], [7]])):
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), 1)
        positions = mask.long().cumsum(1)[:, -tokens.size(1):] - 1
        slots = torch.arange(cache.length, mask.size(1))
        expected = reference(input_ids=tokens, attention_mask=mask, position_ids=positions,
                             cache_position=slots, past_key_values=expected.past_key_values, use_cache=True)
        logits, cache = native.decode(tokens, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
        check_kv(cache, expected.past_key_values)


def test_tiled_sdpa_multi_image_gradients_and_cached_suffix():
    """Compare tiled text attention with eager LLaVA-NeXT across a padded AnyRes batch."""
    native, reference = pair(text_query_chunk_size=3)
    a, b = torch.randn(3, 7, 14), torch.randn(3, 14, 7)
    batch = LlavaNextProcessor(native.config)(
        [[[1], a, [7], b, [4]], [[1, 6], b, [3]]], answers=[[6, 2], [4, 5]], padding_side="left",
    )
    mask = batch["attention_mask"]
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    tokens = torch.tensor([[8, 5, 3, 9, 2], [4, 3, 7, 6, 2]])
    assert native.config.text_query_chunk_size < min(mask.size(1), tokens.size(1))

    expected = reference.train()(**batch, position_ids=positions, use_cache=False)
    actual = native.train().inspect(**batch)
    # Eager attention and SDPA can differ on fully masked left-padding queries.
    close(actual.logits[mask], expected.logits[mask])
    close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    for name in ("model.multi_modal_projector.linear_1.weight",
                 "model.language_model.layers.0.self_attn.k_proj.weight", "model.image_newline"):
        grad = native.get_parameter(name).grad
        assert grad is not None and grad.count_nonzero(), name
        close(grad, reference.get_parameter(name).grad)

    with torch.no_grad():
        batch.pop("labels")
        expected = reference.eval()(**batch, position_ids=positions, use_cache=True)
        first, cache = native.eval().prefill(**batch)
        close(first, expected.logits[:, -1])

        slots = torch.arange(mask.size(1), mask.size(1) + tokens.size(1))
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), 1)
        positions = mask.long().cumsum(1)[:, -tokens.size(1):] - 1
        expected = reference(input_ids=tokens, attention_mask=mask, position_ids=positions,
                             cache_position=slots, past_key_values=expected.past_key_values, use_cache=True)
        logits, _ = native.decode(tokens, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
