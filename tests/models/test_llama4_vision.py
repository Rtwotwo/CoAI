"""Local CPU contracts for Llama 4 image features and packed prompts.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/processing_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/image_processing_llama4_fast.py
https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/raw/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json
https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/raw/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json
"""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from coai.models.vision_language.llama4_vl.processing_llama4_vl import Llama4Processor
from coai.models.vision_language.llama4_vl.vision import (
    Llama4MultiModalProjector, Llama4VisionConfig, Llama4VisionModel,
)


def _config(pad=0):
    return SimpleNamespace(
        vision_config=Llama4VisionConfig(), text_config=SimpleNamespace(hidden_size=24),
        vocab_size=64, pad_token_id=pad, image_token_id=58, boi_token_index=59, eoi_token_index=60,
        image_separator_id=61, tile_x_separator_id=62, tile_y_separator_id=63, media_ids=tuple(range(58, 64)),
    )


def test_tiny_and_released_geometry():
    tiny = Llama4VisionConfig()
    assert (tiny.image_size, tiny.patch_size, tiny.hidden_size, tiny.num_hidden_layers) == (16, 4, 32, 2)
    assert (tiny.intermediate_size, tiny.vision_output_dim, tiny.tokens_per_tile) == (128, 32, 4)
    with pytest.raises(FrozenInstanceError):
        tiny.image_size = 32
    released = Llama4VisionConfig.released()
    assert (released.image_size, released.patch_size, released.tokens_per_tile) == (336, 14, 144)
    assert (released.hidden_size, released.intermediate_size, released.num_hidden_layers,
            released.num_attention_heads) == (1408, 5632, 34, 16)
    assert released.projector_input_dim == released.projector_output_dim == released.vision_output_dim == 4096
    for cfg in (tiny, released):
        data = cfg.to_dict()
        assert data["model_type"] == "llama4_vision_model"
        assert Llama4VisionConfig.from_dict(data) == cfg


@pytest.mark.parametrize("option", [
    dict(image_size=20), dict(patch_size=0), dict(hidden_size=40), dict(pixel_shuffle_ratio=0.75),
    dict(intermediate_size=96), dict(projector_input_dim=16), dict(projector_output_dim=16),
    dict(rope_theta=0), dict(attention_dropout=-0.5), dict(projector_dropout=1.1),
])
def test_invalid_geometry(option):
    with pytest.raises(ValueError):
        Llama4VisionConfig(**option)


def test_tiles_are_independent_and_attention_is_unmasked():
    cfg = _config()
    model = Llama4VisionModel(cfg.vision_config).eval()
    projector = Llama4MultiModalProjector(cfg)
    images = torch.randn(2, 3, 16, 16)
    features = model(images, attention_mask=torch.zeros(2, 17, dtype=torch.bool))
    assert features.shape == (2, 4, 32)
    torch.testing.assert_close(features, torch.cat([model(tile[None]) for tile in images]))
    assert projector(features).shape == (2, 4, 24)
    assert list(projector.state_dict()) == ["linear_1.weight"]
    with pytest.raises(ValueError, match="pixel_values"):
        model(torch.randn(1, 3, 8, 32))


@pytest.mark.parametrize("shape, grid", [
    ((4, 12), (1, 1)), ((16, 32), (1, 2)), ((32, 16), (2, 1)), ((23, 25), (2, 2)),
    ((30, 42), (2, 3)), ((83, 109), (4, 4)), ((1, 500), (1, 16)), ((1000, 3), (16, 1)),
])
def test_grid_plans_tile_and_patch_counts(shape, grid):
    processor = Llama4Processor(_config())
    assert processor.tile_grid(*shape) == grid
    count = grid[0] * grid[1]
    tiles = count + int(count > 1)
    batch = processor([[torch.zeros(3, *shape)]])
    assert batch["pixel_values"].shape == (tiles, 3, 16, 16)
    assert (batch["input_ids"] == 58).sum() == tiles * 4
    assert batch["input_ids"].numel() == 3 + tiles * 4 + (count if count > 1 else 0)


def test_tile_order_and_differentiable_overview():
    processor = Llama4Processor(_config())
    quadrants = torch.tensor([[-1., 0.], [0.5, 1.]])
    image = quadrants.repeat_interleave(16, 0).repeat_interleave(16, 1).expand(3, -1, -1).requires_grad_()
    tiles = processor.preprocess(image)
    torch.testing.assert_close(tiles[:4], quadrants.flatten()[:, None, None, None].expand(4, 3, 16, 16))
    torch.testing.assert_close(tiles[-1, 0, ::15, ::15], quadrants)
    tiles[-1].sum().backward()
    assert (image.grad > 0).all()


def test_rgb_normalization_and_bottom_right_padding():
    processor = Llama4Processor(_config())
    raw = torch.tensor([0, 64, 255], dtype=torch.uint8)[:, None, None].expand(3, 8, 16)
    tile = processor.preprocess(raw)
    rgb = torch.tensor([-1., -0.5, 1.], dtype=torch.bfloat16)
    torch.testing.assert_close(tile[0, :, :8], rgb[:, None, None].expand(3, 8, 16))
    assert (tile[0, :, 8:] == -1).all()
    normalized = torch.ones(3, 16, 8)
    narrow = processor.preprocess(normalized)
    torch.testing.assert_close(narrow[0, :, :, :8], normalized)
    assert (narrow[0, :, :, 8:] == -1).all()


@pytest.mark.parametrize("side", ["left", "right"])
def test_interleaved_images_padding_and_answers(side):
    processor = Llama4Processor(_config())
    wide, square, tall = (torch.full((3, *shape), value)
                          for shape, value in [((16, 32), 0.1), ((16, 16), 0.2), ((32, 16), 0.3)])
    batch = processor([[[1], wide, torch.tensor([2]), square], [[3, 0]], [tall, [4]]],
                      answers=[[5, 6], [7], [8]], padding_side=side)
    assert set(batch) == {"input_ids", "attention_mask", "labels", "pixel_values"}
    slots = [58] * 4
    wide_ids = [59] + slots + [62] + slots + [63, 61] + slots + [60]
    tall_ids = [59] + slots + [63] + slots + [63, 61] + slots + [60]
    square_ids = [59, 61] + slots + [60]
    prompts = [[1] + wide_ids + [2] + square_ids, [3, 0], tall_ids + [4]]
    for idx, (prompt, answer) in enumerate(zip(prompts, [[5, 6], [7], [8]])):
        mask = batch["attention_mask"][idx]
        assert mask.dtype == torch.bool
        assert mask[0 if side == "right" else -1]
        assert batch["input_ids"][idx, mask].tolist() == prompt + answer
        assert batch["labels"][idx, mask].tolist() == [-100] * len(prompt) + answer
        assert (batch["input_ids"][idx, ~mask] == 0).all()
        assert (batch["labels"][idx, ~mask] == -100).all()
    expected = torch.tensor([0.1] * 3 + [0.2] + [0.3] * 3)
    torch.testing.assert_close(batch["pixel_values"].mean((1, 2, 3)), expected)


def test_text_only_and_invalid_inputs():
    processor = Llama4Processor(_config(pad=None))
    assert set(processor([[[1, 2]]])) == {"input_ids", "attention_mask"}
    with pytest.raises(ValueError, match="pad_token_id"):
        processor([[[1]], [[2, 3]]])
    with pytest.raises(ValueError, match="answer"):
        processor([[[1]]], answers=[[]])
    with pytest.raises(ValueError, match="media"):
        processor([[[1]]], answers=[[58]])
    for invalid in ([-1], [64], [59], torch.empty(3, 0, 4), torch.ones(4, 16, 16),
                    torch.zeros(3, 16, 16, dtype=torch.int32), torch.full((3, 16, 16), float("nan"))):
        with pytest.raises(ValueError):
            processor([[invalid]])
