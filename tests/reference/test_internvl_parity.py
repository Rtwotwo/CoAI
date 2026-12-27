"""Offline CPU parity with actual Transformers InternVL towers and decoders.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/modeling_internvl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/got_ocr2/image_processing_got_ocr2.py
"""

import sys

import pytest
import torch

from coai.models.vision_language.internvl import (
    InternVLConfig, InternVLForConditionalGeneration, InternVLProcessor,
)


@pytest.fixture
def hf(monkeypatch):
    library = pytest.importorskip("transformers")
    if library.__version__ != "4.57.3":
        pytest.skip("Reference targets Transformers 4.57.3")
    for name in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(library.utils.import_utils, name, False)
    return library


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


def test_released_parameter_layout_on_meta(hf):
    config = InternVLConfig.released()
    external = hf.InternVLConfig.from_dict(config.to_transformers_dict())
    with torch.device("meta"):
        native = InternVLForConditionalGeneration(config)
        ref = hf.InternVLForConditionalGeneration(external)
    assert all(p.is_meta for p in ref.parameters())
    assert sum(p.numel() for p in ref.parameters()) == 938_193_024
    native.load_state_dict(ref.state_dict(), strict=True)


def pair(hf, family, backend):
    # Start with an independently constructed HF config and HF-initialized tensors.
    vision = dict(image_size=[16, 16], patch_size=[4, 4], hidden_size=24, intermediate_size=40,
                  num_hidden_layers=2, num_attention_heads=3, attention_bias=True)
    text = dict(model_type=family, vocab_size=96, hidden_size=32, intermediate_size=48,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    if family == "llama":
        vision.update(use_qk_norm=True, norm_type="rms_norm", use_mean_pooling=False)
    else:
        # Exercise the 1B checkpoint's scaling both below and above the base length.
        text.update(rope_theta=1000000., max_position_embeddings=14,
                    rope_scaling={"rope_type": "dynamic", "factor": 2.})
    external = hf.InternVLConfig(text_config=text, vision_config=vision, image_token_id=95,
                                 image_seq_length=4, downsample_ratio=0.5, pad_token_id=0)
    external._attn_implementation = backend
    ref = hf.InternVLForConditionalGeneration(external).eval()
    assert ref.model.language_model.config.model_type == family
    # Zero position tables would hide interpolation or transposition errors.
    with torch.no_grad():
        ref.vision_tower.embeddings.position_embeddings.normal_(std=0.03)
        ref.vision_tower.embeddings.cls_token.normal_(std=0.03)
    cfg = InternVLConfig.from_dict({**external.to_dict(), "attention_backend": backend})
    native = InternVLForConditionalGeneration(cfg).eval()
    native.load_state_dict(ref.state_dict(), strict=True)
    return ref, native


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_forward_backward_and_spatial_order(hf, family):
    torch.manual_seed(361)
    ref, native = pair(hf, family, "eager")
    grid = torch.arange(2 * 4 * 4 * 7).reshape(2, 4, 4, 7)
    close(native.model.pixel_shuffle(grid), ref.model.pixel_shuffle(grid))
    block = [95] * 4
    ids = torch.tensor([[1, *block, 5, *block, 6, 7, 8],
                        [1, 8, 2, 5, 3, *block, 4, 8, 9, 7]])
    labels = torch.full_like(ids, -100)
    labels[:, -3:] = ids[:, -3:]
    pixels = torch.randn(3, 3, 16, 16, requires_grad=True)
    source = pixels.detach().clone().requires_grad_()
    expected = ref(input_ids=ids, pixel_values=source, labels=labels, use_cache=False, output_hidden_states=True)
    actual = native.inspect(ids, pixel_values=pixels, output_hidden_states=True)
    close(actual.image_hidden_states, expected.image_hidden_states)
    close(native.lm_head(actual.last_hidden_state), expected.logits)
    for a, b in zip(actual.hidden_states, expected.hidden_states, strict=True):
        close(a, b)
    loss = native.loss(ids, labels, pixel_values=pixels)
    close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    close(pixels.grad, source.grad)
    assert pixels.grad.abs().sum() > 0
    reference = dict(ref.named_parameters())
    for name, param in native.named_parameters():
        assert param.grad is not None and reference[name].grad is not None, name
        close(param.grad, reference[name].grad)

    with torch.no_grad():
        larger = torch.randn(2, 3, 20, 24)
        got = native.vision_tower(larger, output_attentions=True, output_hidden_states=True)
        # In 4.57.3 the tower reads recording flags from config but its
        # forward signature does not accept them as keyword arguments.
        ref.vision_tower.config.output_attentions = True
        ref.vision_tower.config.output_hidden_states = True
        want = ref.vision_tower(larger)
        close(got.last_hidden_state, want.last_hidden_state)
        for a, b in zip(got.attentions, want.attentions, strict=True):
            close(a, b)
        for a, b in zip(got.hidden_states, want.hidden_states, strict=True):
            close(a, b)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_padding_and_cached_decode(hf, family, backend):
    torch.manual_seed(209)
    ref, native = pair(hf, family, backend)
    ids = torch.tensor([[1, *([95] * 8), 4, 5, 6, 7],
                        [0, 0, 0, 0, 1, 8, *([95] * 4), 4, 8, 2],
                        [1, 4, 3, 9, 2, 0, 0, 0, 0, 0, 0, 0, 0]])
    mask = ids.ne(0)
    pixels = torch.randn(3, 3, 16, 16)
    prompt = dict(input_ids=ids, pixel_values=pixels, attention_mask=mask)
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    expected = ref(**prompt, position_ids=positions, use_cache=True)
    actual = native.inspect(**prompt, use_cache=True)
    close(actual.position_ids, positions)
    # Fully masked queries have backend-specific values. They never become visible keys.
    close(native.lm_head(actual.last_hidden_state)[mask], expected.logits[mask])
    logits, cache = native.prefill(**prompt)
    last = torch.tensor([12, 12, 4])
    close(logits, expected.logits[torch.arange(3), last])

    def compare_cache():
        assert cache.length == expected.past_key_values.get_seq_length()
        close(cache.key_mask, mask)
        close(cache.next_position, mask.sum(1))
        for i, layer in enumerate(cache.kv.layers):
            for key, upstream in zip(("key", "value"), expected.past_key_values[i], strict=True):
                close(layer[key].transpose(1, 2)[mask], upstream.transpose(1, 2)[mask])

    compare_cache()
    for width in (1, 3, 1):
        tokens = torch.randint(3, 90, (len(ids), width))
        physical = torch.arange(mask.size(1), mask.size(1) + width)
        positions = mask.sum(1)[:, None] + torch.arange(width)
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), 1)
        expected = ref(input_ids=tokens, attention_mask=mask, position_ids=positions, cache_position=physical,
                       past_key_values=expected.past_key_values, use_cache=True)
        logits, cache = native.decode(tokens, cache, attention_mask=mask, cache_position=physical)
        close(logits, expected.logits)
        compare_cache()


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_sharded_checkpoint_interchange(hf, family, tmp_path):
    torch.manual_seed(98)
    ref, native = pair(hf, family, "eager")
    prompt = dict(input_ids=torch.tensor([[1, 95, 95, 95, 95, 7]]), pixel_values=torch.randn(1, 3, 16, 16))
    ref.save_pretrained(tmp_path / "hf", safe_serialization=True, max_shard_size="70KB")
    loaded = InternVLForConditionalGeneration.from_pretrained(tmp_path / "hf")
    close(loaded(**prompt), ref(**prompt, use_cache=False).logits)
    native.save_safetensors(tmp_path / "native", max_shard_bytes=70000)
    upstream = hf.InternVLForConditionalGeneration.from_pretrained(
        tmp_path / "native", local_files_only=True, attn_implementation="eager",
    )
    close(upstream(**prompt, use_cache=False).logits, native(**prompt))


def _normalize_rgb(pixels):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (pixels.float() / 255 - mean) / std


@pytest.mark.parametrize("height,width,rows", [(41, 17, 5), (111, 37, 6)])
def test_uint8_portrait_canvas_and_thumbnail_match_pillow(height, width, rows):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    rgb = torch.randint(256, (height, width, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(12))
    actual = InternVLProcessor(InternVLConfig()).tiles(rgb.permute(2, 0, 1))

    # Pillow can filter tall images vertically first, changing intermediate byte rounding.
    # https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Resample.c#L822-L825
    source = Image.fromarray(rgb.numpy())
    canvas = source.resize((32, 16 * rows), Image.Resampling.BICUBIC)
    views = [canvas.crop((x, y, x + 16, y + 16)) for y in range(0, canvas.height, 16) for x in (0, 16)]
    views.append(source.resize((16, 16), Image.Resampling.BICUBIC))
    pixels = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2)
    torch.testing.assert_close(actual, _normalize_rgb(pixels), atol=0, rtol=0)


@pytest.mark.parametrize("missing", ["PIL", "numpy"])
def test_uint8_tiling_torch_fallback(monkeypatch, missing):
    monkeypatch.setitem(sys.modules, missing, None)
    image = torch.arange(3 * 41 * 17, dtype=torch.uint8).view(3, 41, 17)
    tiles = InternVLProcessor(InternVLConfig()).tiles(image)
    assert tiles.shape == (11, 3, 16, 16)
    thumbnail = torch.nn.functional.interpolate(image[None], (16, 16), mode="bicubic",
                                                align_corners=False, antialias=True)
    torch.testing.assert_close(tiles[-1:], _normalize_rgb(thumbnail), atol=0, rtol=0)


def test_reference_tiling_and_thumbnails(hf):
    pytest.importorskip("PIL")
    from transformers.models.got_ocr2.image_processing_got_ocr2 import (
        GotOcr2ImageProcessor, get_optimal_tiled_canvas,
    )

    torch.manual_seed(12)
    native = InternVLProcessor(InternVLConfig())
    ref = GotOcr2ImageProcessor(size=dict(height=16, width=16), crop_to_patches=True,
                                image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    sizes = [(16, 16), (16, 32), (64, 64), (41, 17), (27, 49)]
    images = [torch.randint(256, (3, h, w), dtype=torch.uint8) for h, w in sizes]
    for size in sizes:
        assert native.grid(*size) == get_optimal_tiled_canvas(size, (16, 16), 1, 12)
    expected = ref(images=images, return_tensors="pt", input_data_format="channels_first")
    actual = [native.tiles(x) for x in images]
    assert list(map(len, actual)) == expected.num_patches.tolist()
    # One byte in the channel with the smallest standard deviation sets the normalized bound.
    torch.testing.assert_close(torch.cat(actual), expected.pixel_values, atol=1 / (255 * 0.224) + 1e-6, rtol=0)
