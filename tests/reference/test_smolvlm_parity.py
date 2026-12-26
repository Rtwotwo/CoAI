"""Offline SmolVLM comparisons against the pinned Transformers implementation.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
"""

import pytest
import torch

from coai.models.vision_language.smolvlm import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor


@pytest.fixture
def hf(monkeypatch):
    library = pytest.importorskip("transformers")
    if library.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    for name in ("_torchvision_available", "_librosa_available"):
        monkeypatch.setattr(library.utils.import_utils, name, False)
    return library


def reference(hf, cfg):
    config = hf.SmolVLMConfig.from_dict(cfg.to_transformers_dict())
    config._attn_implementation = cfg.attention_backend
    return hf.SmolVLMForConditionalGeneration(config).eval()


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


def test_released_state_layout(hf):
    cfg = SmolVLMConfig.released()
    with torch.device("meta"):
        native = SmolVLMForConditionalGeneration(cfg)
        upstream = reference(hf, cfg)
    assert {k: t.shape for k, t in native.state_dict().items()} == {
        k: t.shape for k, t in upstream.state_dict().items()
    }


@pytest.mark.parametrize("backend,scale", [("eager", 2), ("sdpa", 4)])
def test_padded_stacks_gradients_and_cached_suffix(hf, backend, scale):
    torch.manual_seed(195)
    side = 8 * scale
    cfg = SmolVLMConfig(attention_backend=backend, scale_factor=scale, vision_config=dict(image_size=side))
    ref = reference(hf, cfg)
    model = SmolVLMForConditionalGeneration(cfg).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    block = [cfg.image_token_id] * cfg.image_seq_len
    ids = torch.tensor([
        [1, *block, 5, *block, 7, 8],
        [0, 0, 1, *block, 9, 10, 11, 0, 0],
        [0, 0, 0, 1, 6, 5, 9, 4, 0, 0, 0, 0],
    ])
    valid = ids.ne(0)
    positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
    labels = torch.full_like(ids, -100)
    labels[0, -2:], labels[1, 8:10], labels[2, 6:8] = ids[0, -2:], ids[1, 8:10], ids[2, 6:8]
    pixels = torch.randn(3, 2, 3, side, side)
    pixels[1, 0].zero_()
    pixels[2].zero_()
    mask = torch.ones(3, 2, side, side, dtype=torch.long)
    mask[0, 1, side // 2 + 1:] = 0
    mask[1, 1, :, side // 2:] = 0
    # A zero slot with a nonzero mask must still be discarded.
    native_pixels = pixels.clone().requires_grad_()
    prompt = dict(input_ids=ids, pixel_values=native_pixels, attention_mask=valid, pixel_attention_mask=mask)
    slots = torch.arange(ids.size(1))
    expected = ref(
        **dict(prompt, pixel_values=pixels.requires_grad_()), position_ids=positions,
        cache_position=slots, use_cache=True, labels=labels,
    )
    actual = model.inspect(**prompt, cache_position=slots, use_cache=True)
    close(actual.position_ids, positions)
    close(actual.image_hidden_states, expected.image_hidden_states)
    # Fully masked leading queries have undefined attention in eager mode.
    # SDPA also agrees at these discarded positions.
    compare_at = valid if backend == "eager" else torch.ones_like(valid)
    close(model.lm_head(actual.last_hidden_state)[compare_at], expected.logits[compare_at])
    logits, cache = model.prefill(**prompt)
    close(logits, expected.logits[torch.arange(3), [11, 9, 7]])
    for i, layer in enumerate(cache.kv.layers):
        for name, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
            close(layer[name].transpose(1, 2)[compare_at], tensor.transpose(1, 2)[compare_at])

    loss = model.loss(**prompt, labels=labels)
    close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    close(native_pixels.grad, pixels.grad)
    assert native_pixels.grad[0, 1].abs().sum() > 0 and not native_pixels.grad[2].any()
    params = dict(ref.named_parameters())
    for name, weight in model.named_parameters():
        assert weight.grad is not None, name
        close(weight.grad, params[name].grad)

    suffix = torch.tensor([[21, 22, 23], [24, 25, 26], [27, 28, 29]])
    active = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.bool)
    keys = torch.cat((valid, active), 1)
    slots = torch.arange(ids.size(1), keys.size(1))
    pos = (keys.long().cumsum(1) - 1).masked_fill(~keys, 1)[:, -3:]
    with torch.no_grad():
        continued = ref(
            input_ids=suffix, attention_mask=keys, position_ids=pos,
            past_key_values=expected.past_key_values, cache_position=slots, use_cache=True,
        )
    got, updated = model.decode(suffix, cache, attention_mask=keys, cache_position=slots)
    close(got, continued.logits)
    close(updated.next_position, keys.sum(1))
    assert updated.length == keys.size(1) and cache.length == ids.size(1)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_padding_sentinel_and_interrupted_markers(hf, backend):
    torch.manual_seed(84)
    cfg = SmolVLMConfig(attention_backend=backend)
    ref = reference(hf, cfg)
    model = SmolVLMForConditionalGeneration.from_state_dict(cfg, ref.state_dict())
    pixels = torch.zeros(2, 2, 3, 16, 16)
    mask = torch.zeros(2, 2, 16, 16, dtype=torch.bool)
    for padding in (None, mask):
        got = model.get_image_features(pixels, padding)
        assert got.size(0) == 1
        close(got, ref.get_image_features(pixels, padding))
        text = torch.tensor([[1, 7], [1, 8]])
        close(model(text, pixel_values=pixels, pixel_attention_mask=padding), model(text))
    pixels[1, 1].normal_()
    mask[1, 1, :10, :9] = True
    m = cfg.image_token_id
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [1, m, m, 9, m, m, 7]])
    inputs = dict(input_ids=ids, pixel_values=pixels, pixel_attention_mask=mask)
    close(model(**inputs), ref(**inputs, use_cache=False).logits)

    # A nonzero image with an empty key mask survives slot filtering.
    # Its positions all use table entry zero, and its logits use a finite bias.
    pixels[0, 0].normal_()
    actual = model.get_image_features(pixels, mask)
    expected = ref.get_image_features(pixels, mask)
    close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, param in model.model.vision_model.named_parameters():
        close(param.grad, ref.model.vision_model.get_parameter(name).grad)


def test_sharded_safetensors_both_directions(hf, tmp_path):
    cfg = SmolVLMConfig()
    ref = reference(hf, cfg)
    ref.save_pretrained(tmp_path / "hf", safe_serialization=True, max_shard_size="150KB")
    model = SmolVLMForConditionalGeneration.from_pretrained(tmp_path / "hf")
    model.save_safetensors(tmp_path / "coai", max_shard_bytes=150000)
    restored = hf.SmolVLMForConditionalGeneration.from_pretrained(
        tmp_path / "coai", local_files_only=True, attn_implementation="sdpa",
    )
    inputs = SmolVLMProcessor(cfg)([[[1], torch.randn(2, 3, 16, 16), [7]]])
    expected = ref(**inputs, use_cache=False).logits
    close(model(**inputs), expected)
    close(restored(**inputs, use_cache=False).logits, expected)


def test_rgb_tile_order_and_normalization(hf):
    pytest.importorskip("PIL")
    from transformers.models.smolvlm.image_processing_smolvlm import SmolVLMImageProcessor

    image = torch.randint(256, (3, 17, 35), dtype=torch.uint8)
    processor = SmolVLMProcessor(SmolVLMConfig(), longest_edge=48)
    views = processor.views(image)
    upstream = SmolVLMImageProcessor(size={"longest_edge": 48}, max_image_size={"longest_edge": 16})
    expected = upstream(images=[image.numpy()], return_tensors="pt", return_row_col_info=True)
    close(views.pixels, expected["pixel_values"][0])
    close(views.mask, expected["pixel_attention_mask"][0].bool())
    assert (views.rows, views.columns) == (expected["rows"][0][0], expected["cols"][0][0])
