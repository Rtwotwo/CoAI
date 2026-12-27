"""Check LLaVA host batching against fresh native processor calls.

https://github.com/Rtwotwo/CoAI/tree/main/src/coai/models/vision_language
https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/llava_next_video/video.py
"""

import pytest
import torch

from coai.inference.ragged_inputs import collate_llava_rows, encode_llava_rows
from coai.models import (
    LlavaConfig, LlavaNextConfig, LlavaNextProcessor, LlavaNextVideoConfig, LlavaNextVideoProcessor,
    LlavaProcessor,
)


_NATIVE = (
    (LlavaConfig, LlavaProcessor),
    (LlavaNextConfig, LlavaNextProcessor),
    (LlavaNextVideoConfig, LlavaNextVideoProcessor),
)


@pytest.mark.parametrize("config_type,processor_type", _NATIVE)
def test_encode_once_and_select_rows(config_type, processor_type, monkeypatch):
    config = config_type(pad_token_id=17)
    native = processor_type(config)
    sizes = [(16, 16)] * 3 if config_type is LlavaConfig else [(16, 32), (32, 32), (48, 16)]
    a, b, c = [torch.randn(3, h, w, requires_grad=True) for h, w in sizes]
    rows = [[[17, 4, 17]], [a, b, [17, 8]], [[9]], [[5], c]]
    orders = [(3, 0, 1, 3, 2), (0, 3), (2, 0), (1,)]
    expected = [native([row], device="cpu") for row in rows]
    reference = {
        (order, side): native([rows[i] for i in order], device="cpu", padding_side=side)
        for order in orders for side in ("left", "right")
    }

    calls = []
    original = processor_type.__call__

    def counted(self, requests, **kwargs):
        calls.append(len(requests))
        return original(self, requests, **kwargs)

    monkeypatch.setattr(processor_type, "__call__", counted)
    prompts = encode_llava_rows(config, rows)
    assert isinstance(prompts, tuple)
    assert calls == [1] * len(rows)
    for image in (a, b, c):
        image.detach().zero_()
    for prompt, single in zip(prompts, expected, strict=True):
        assert prompt["attention_mask"].all()
        assert all(t.device.type == "cpu" and not t.requires_grad for t in prompt.values())
        torch.testing.assert_close(prompt, single, atol=0, rtol=0)

    for (order, side), target in reference.items():
        selected = [prompts[i] for i in order]
        batch = collate_llava_rows(config, selected, device=torch.device("cpu"), padding_side=side)
        torch.testing.assert_close(batch, target, atol=0, rtol=0)
    assert calls == [1] * len(rows)


@pytest.mark.parametrize("side", ["left", "right"])
def test_adjacent_clips_and_rows_preserve_frame_counts(side, monkeypatch):
    config = LlavaNextVideoConfig(pad_token_id=17)
    native = LlavaNextVideoProcessor(config)
    a = torch.randn(3, 3, 16, 20, requires_grad=True)
    b = torch.zeros(1, 3, 16, 16)
    c = torch.randint(256, (2, 3, 23, 15), dtype=torch.uint8)
    d = torch.randn(2, 3, 16, 16)
    e = torch.randn(4, 3, 12, 18)
    rows = [[a, b], [c, d], [e], [[17]], [d, torch.randn(3, 16, 32), [7], b, torch.randn(3, 32, 32)]]
    orders = [(1, 0, 2, 3, 4, 0), (2, 1), (1, 1), (0,), (4, 3), (3,)]
    expected = [native([rows[i] for i in order], padding_side=side) for order in orders]
    prompts = encode_llava_rows(config, rows)
    for prompt, row in zip(prompts, rows, strict=True):
        torch.testing.assert_close(prompt, native([row]), atol=0, rtol=0)
    assert prompts[0]["video_frame_counts"].tolist() == [3, 1]
    assert "video_frame_counts" not in prompts[1]
    assert not prompts[0]["pixel_values_videos"].requires_grad

    # Normalized center crops may be views of caller storage before packing.
    for clip in (a, b, c, d, e):
        clip.detach().fill_(42)

    def unexpected(*args, **kwargs):
        pytest.fail("Collation repeated native preprocessing")

    monkeypatch.setattr(LlavaNextVideoProcessor, "__call__", unexpected)
    monkeypatch.setattr(LlavaNextVideoProcessor, "preprocess_video", unexpected)
    monkeypatch.setattr(LlavaNextVideoProcessor, "_views", unexpected)
    for order, target in zip(orders, expected, strict=True):
        selected = [prompts[i] for i in order]
        batch = collate_llava_rows(config, selected, device="cpu", padding_side=side)
        torch.testing.assert_close(batch, target, atol=0, rtol=0)


@pytest.mark.parametrize("config_type,processor_type", _NATIVE)
def test_raw_rgb_reordered_with_normalized_pixels(config_type, processor_type):
    pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    config = config_type()
    raw = torch.randint(256, (3, 31, 35), dtype=torch.uint8)
    rows = [[raw, [5]], [[7], torch.randn(3, 16, 16, dtype=torch.float16)]]
    prompts = encode_llava_rows(config, rows)
    for order in ((0, 1), (1, 0)):
        selected = [prompts[i] for i in order]
        batch = collate_llava_rows(config, selected, device="cpu")
        target = processor_type(config)([rows[i] for i in order], padding_side="right")
        torch.testing.assert_close(batch, target, atol=0, rtol=0)


@pytest.mark.parametrize("config_type,processor_type", _NATIVE[1:])
def test_mixed_precision_within_one_row_survives_reordering(config_type, processor_type):
    config = config_type()
    native = processor_type(config)
    image = torch.randn(3, 32, 32)
    rows = [[image.half()[:, :16], image], [image]]
    if config_type is LlavaNextVideoConfig:
        clip = torch.randn(3, 3, 16, 20)
        rows[0].extend([clip[:1].half(), clip])
        rows[1].append(clip[:2])

    # The first image and first clip independently choose the native batch dtypes.
    prompts = encode_llava_rows(config, rows)
    for prompt, row in zip(prompts, rows, strict=True):
        torch.testing.assert_close(prompt, native([row]), atol=0, rtol=0)
    expected = [native(order, padding_side="right") for order in (rows, rows[::-1])]
    image.zero_()
    if config_type is LlavaNextVideoConfig:
        clip.zero_()
    for order, target in zip((prompts, prompts[::-1]), expected, strict=True):
        batch = collate_llava_rows(config, order, device="cpu")
        torch.testing.assert_close(batch, target, atol=0, rtol=0)


@pytest.mark.parametrize("config_type,processor_type", _NATIVE)
def test_no_pad_id_required_for_equal_lengths(config_type, processor_type):
    config = config_type(pad_token_id=None)
    rows = [[[4]], [[8]], [[5, 6]]]
    prompts = encode_llava_rows(config, rows)
    target = processor_type(config)(rows[:2])
    torch.testing.assert_close(collate_llava_rows(config, prompts[:2], device="cpu"), target)
    with pytest.raises(ValueError, match="pad_token_id"):
        collate_llava_rows(config, prompts, device="cpu")


@pytest.mark.parametrize("config_type", [LlavaConfig, LlavaNextConfig, LlavaNextVideoConfig])
def test_reject_malformed_rows(config_type):
    config = config_type()
    for rows in (
        [], [[]], [[[]]], [[1]], [["text"]], [[[True]]], [[[-1]]], [[[config.vocab_size]]],
        [[[config.image_token_id]]], [[torch.tensor([5])]], [[torch.empty(3, 16)]],
        [[torch.empty(3, 0, 16)]], [[torch.ones(1, 16, 16)]], [[torch.ones(3, 16, 16, dtype=torch.long)]],
        [[torch.full((3, 16, 16), float("nan"))]], [[torch.empty(3, 16, 16, device="meta")]],
        [[torch.zeros(3, 16, 16).to_sparse()]],
    ):
        with pytest.raises(ValueError):
            encode_llava_rows(config, rows)
    if config_type is not LlavaNextVideoConfig:
        with pytest.raises(ValueError):
            encode_llava_rows(config, [[torch.randn(1, 3, 16, 16)]])
    if config_type is LlavaConfig:
        with pytest.raises(ValueError, match="resolution"):
            encode_llava_rows(config, [[torch.randn(3, 16, 32)]])


def test_reject_invalid_video_parts():
    config = LlavaNextVideoConfig()
    for part in (
        [config.video_token_id], torch.empty(0, 3, 16, 16), torch.zeros(2, 1, 16, 16),
        torch.zeros(2, 3, 16, 16, dtype=torch.long), torch.full((1, 3, 16, 16), float("inf")),
        torch.empty(1, 3, 16, 16, device="meta"), torch.zeros(1, 1, 3, 16, 16),
    ):
        with pytest.raises(ValueError):
            encode_llava_rows(config, [[[5], part]])


def test_reject_unsupported_family_empty_selection_and_bad_padding():
    config = LlavaConfig()
    prompts = encode_llava_rows(config, [[[5]]])
    with pytest.raises(ValueError, match="Unsupported"):
        encode_llava_rows(config.text_config, [[[5]]])
    with pytest.raises(ValueError, match="Unsupported"):
        collate_llava_rows(config.text_config, prompts, device="cpu")
    with pytest.raises(ValueError):
        collate_llava_rows(config, (), device="cpu")
    with pytest.raises(ValueError, match="padding"):
        collate_llava_rows(config, prompts, device="cpu", padding_side="middle")
