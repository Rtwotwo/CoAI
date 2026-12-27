"""Native AnyRes view splitting, spatial unpadding and gradient equivalence.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import replace
from itertools import product

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor
from coai.models.vision_language.llava_next.anyres import ImageLayout, batch_layouts
from coai.models.vision_language.llava_next.modeling_llava_next import merge_features
from coai.models.vision_language.llava_next.tile_projection import (
    TileLimits, _write_views, plan_tiles,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _build(device="cpu", **changes):
    torch.manual_seed(428)
    config = replace(AutoConfig.for_model("llava_next"), **changes)
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    return model, LlavaNextProcessor(config)


@pytest.mark.parametrize("p", [2, 3, 4, 7])
def test_exact_raster_with_odd_residuals_and_fully_hidden_tiles(p):
    """Label each patch uniquely so swaps and missing newline writes are visible."""
    for rows, columns in product((1, 2, 3), repeat=2):
        h, w = rows * p, columns * p
        margins = {(i, 0) for i in range(h // 2 + 1)} | {(0, i) for i in range(w // 2 + 1)}
        for top, left in margins:
            layout = ImageLayout((h, w), (h, w), rows, columns, p, top, left)
            count = layout.tiles
            data = torch.arange(count * p * p * 2, dtype=torch.float32).view(count, p * p, 2)
            newline = torch.tensor([-10., -11.])
            full = merge_features(data, layout, newline)
            for limit in (1, 2, max(1, count - 1), count + 1):
                actual = torch.full((layout.tokens, 2), torch.nan)
                for start in range(0, count, limit):
                    _write_views(actual, data[start:start + limit], start, layout, newline)
                assert torch.equal(actual, full), (layout, limit)


def test_schedule_no_dtype_promotion_and_exact_global_coverage():
    model, processor = _build()
    images = [torch.rand(3, h, w) for h, w in ((16, 32), (32, 32), (32, 16), (32, 32))]
    prompt = processor([images])
    layouts = batch_layouts(model.config, prompt["image_sizes"])
    groups = model.model.tile_groups(prompt["pixel_values"], layouts)
    groups = [x.double() if i % 2 else x for i, x in enumerate(groups)]
    single = 3 * 16 * 16 * 4
    for tiles, images, byte_cap, patch_cap in product((1, 4, 17), (1, 2), (2, 7), (3, 9)):
        limits = TileLimits(tiles, images, byte_cap * single, patch_cap * 16)
        calls = plan_tiles(groups, layouts, limits)
        visits = [[] for _ in layouts]
        fragments = [0] * len(layouts)
        for call in calls:
            assert 1 <= len(call.parts) <= images
            assert len({groups[x.image].dtype for x in call.parts}) == 1
            assert 0 < call.tiles <= tiles and 0 < call.input_bytes <= limits.max_bytes
            assert call.patches == call.tiles * 16 <= limits.max_patches
            assert sum(groups[x.image][x.first:x.stop].nbytes for x in call.parts) == call.input_bytes
            for part in call.parts:
                visits[part.image].extend(range(part.first, part.stop))
                fragments[part.image] += 1
        assert visits == [list(range(x.tiles)) for x in layouts]
        assert sum(c.completed for c in calls) == len(groups)
        assert sum(c.split_images for c in calls) == sum(n > 1 for n in fragments)


@pytest.mark.parametrize("limit", [0, False, True, -1, 2.0, "1"])
def test_bad_limit_never_enters_clip(limit, monkeypatch):
    model, processor = _build()
    batch = processor([[torch.rand(3, 16, 32), [41]]])
    monkeypatch.setattr(model.model, "project_tiles", lambda _: pytest.fail("unexpected CLIP call"))
    with pytest.raises(ValueError, match="max_tiles_per_call"):
        model.prefill(**batch, max_tiles_per_call=limit)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_padded_flat_and_cpu_staged_pixels(device, packed, monkeypatch):
    model, processor = _build(device)
    wide, square = torch.randn(3, 16, 32), torch.randn(3, 32, 32)
    prompt = processor([[[31], wide, square, [44]], [[41, 42]]])
    sizes = prompt["image_sizes"]
    native = {k: v.to(device) for k, v in prompt.items()}
    expected = model.get_image_features(native["pixel_values"], native["image_sizes"])
    ids = model.generate(**native, max_new_tokens=3)
    source = prompt["pixel_values"]
    source[0, 3:] = torch.nan
    if packed:
        source = torch.cat([source[0, :3], source[1]])
    # Preserve the logical contents with a non-contiguous width stride.
    source = torch.stack((source, source), dim=-1)[..., 0]
    assert not source.is_contiguous()
    calls = []
    project = model.model.project_tiles

    def capture(batch):
        assert batch.device.type == device and batch.isfinite().all()
        calls.append(len(batch))
        return project(batch)

    monkeypatch.setattr(model.model, "project_tiles", capture)
    monkeypatch.setattr(model.model, "merge_tiles", lambda *_: pytest.fail("full raster materialized"))
    actual = model.get_image_features(source, sizes, max_tiles_per_call=3)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert calls == [3, 3, 2]
    assert all(x.untyped_storage().nbytes() == x.nbytes for x in actual)
    bounded = dict(native, pixel_values=source, image_sizes=sizes)
    output = model.generate(**bounded, max_tiles_per_call=4, max_new_tokens=3)
    assert calls == [3, 3, 2, 4, 4] and torch.equal(ids, output)
    with pytest.raises(ValueError, match="requires pixel_values"):
        model.prefill(input_ids=native["input_ids"], image_hidden_states=actual, image_sizes=sizes,
                      max_tiles_per_call=1)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_shifted_loss_projection_gradients_and_round_trip(checkpointing, tmp_path):
    model, processor = _build(gradient_checkpointing=checkpointing, vision_feature_layer=(0, -2))
    model.train()
    image = torch.rand(3, 9, 48)
    batch = processor([[[30], image, [31]], [[30], torch.rand(3, 32, 32), [33]]], answers=[[2], [3, 4]])
    pixels = batch.pop("pixel_values").requires_grad_()
    baseline = model.loss(**batch, pixel_values=pixels)
    baseline.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    original = pixels.grad.clone()
    model.zero_grad(set_to_none=True)
    pixels.grad = None
    loss = model.loss(**batch, pixel_values=pixels, max_tiles_per_call=2)
    loss.backward()
    torch.testing.assert_close(loss, baseline, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(pixels.grad, original, atol=2e-6, rtol=2e-5)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], atol=2e-6, rtol=2e-5)
        else:
            assert parameter.grad is None
    model.save_pretrained(tmp_path)
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path).eval()
    assert model.config == restored.config and "max_tiles_per_call" not in restored.config.to_dict()
    torch.testing.assert_close(restored.loss(**batch, pixel_values=pixels, max_tiles_per_call=1), baseline)
