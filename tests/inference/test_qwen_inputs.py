"""Check host selections against fresh calls to both native Qwen processors.

https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/qwen2_5_vl/processing_qwen2_5_vl.py
https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/qwen3_vl/processing_qwen3_vl.py
"""

import pytest
import torch

from coai.inference.qwen_inputs import collate_qwen_rows, encode_qwen_rows
from coai.models import Qwen2_5_VLConfig, Qwen2_5_VLProcessor, Qwen3VLConfig, Qwen3VLProcessor
from coai.models.vision_language.qwen2_5_vl import processing_qwen2_5_vl as qwen25
from coai.models.vision_language.qwen3_vl import processing_qwen3_vl as qwen3


_NATIVE = (
    (Qwen2_5_VLConfig, Qwen2_5_VLProcessor, qwen25),
    (Qwen3VLConfig, Qwen3VLProcessor, qwen3),
)


def _reference(processor, rows, side):
    batch = processor(rows, device="cpu")
    if side == "right":
        # Native processors pad on the left. Rotate only the masked prefix
        # to the end so pad-valued tokens inside the prompt stay visible.
        padding = (~batch["attention_mask"]).sum(1).tolist()
        for key in ("input_ids", "attention_mask"):
            batch[key] = torch.stack([row.roll(-n) for row, n in zip(batch[key], padding, strict=True)])
    return batch


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected visual preprocessing")


@pytest.mark.parametrize("config_type,processor_type,module", _NATIVE)
def test_select_mixed_rows_without_reprocessing(config_type, processor_type, module, monkeypatch):
    config = config_type(text_config={"pad_token_id": 17})
    native = processor_type(config)
    a = torch.randn(3, 16, 8, dtype=torch.float16, requires_grad=True).transpose(-1, -2)
    b = torch.randn(3, 24, 8, dtype=torch.bfloat16)
    c = torch.randn(3, 8, 8, dtype=torch.float64)
    x = torch.randn(5, 3, 8, 16, requires_grad=True)
    y = torch.randn(1, 3, 16, 8, dtype=torch.float64)
    z = torch.randn(2, 3, 8, 8, dtype=torch.float16).transpose(-1, -2)
    text = [17, 2, 17]
    stamps = [[17, 3], [], [4]]
    if module is qwen25:
        first, second, third = qwen25.Video(x, 0.5), qwen25.Video(y, 0.0), qwen25.Video(z, 2.25)
    else:
        first, second, third = qwen3.Video(x, stamps), qwen3.Video(y, [(5, 6)]), qwen3.Video(z)
    rows = [[text], [a, first, [6], b, second], [third, first], [[7], c], [[17]], [a, third]]
    orders = [(3, 2, 0, 1, 2, 4), (5, 1, 5), (5, 5), (1,), (2, 4), (3, 0), (4, 0, 4)]
    singles = [native([row], device="cpu") for row in rows]
    expected = {
        (order, side): _reference(native, [rows[i] for i in order], side)
        for order in orders for side in ("left", "right")
    }
    sources = (a, b, c, x, y, z)
    before = [t.detach().clone() for t in sources]
    calls = []
    original = processor_type.__call__

    def counted(self, requests, **kwargs):
        calls.append(len(requests))
        return original(self, requests, **kwargs)

    monkeypatch.setattr(processor_type, "__call__", counted)
    prompts = encode_qwen_rows(config, rows)
    assert isinstance(prompts, tuple)
    assert calls == [1] * len(rows)
    for source, saved in zip(sources, before, strict=True):
        torch.testing.assert_close(source, saved, rtol=0, atol=0)
        source.detach().zero_()
    assert text == [17, 2, 17] and stamps == [[17, 3], [], [4]]
    text.clear()
    stamps[0].clear()
    for prompt, target in zip(prompts, singles, strict=True):
        assert all(t.device.type == "cpu" and not t.requires_grad for t in prompt.values())
        torch.testing.assert_close(prompt, target, rtol=0, atol=0)
    assert prompts[1]["video_grid_thw"][:, 0].tolist() == [3, 1]
    if module is qwen25:
        assert prompts[1]["second_per_grid_ts"].tolist() == [0.5, 0.0]
    else:
        assert "second_per_grid_ts" not in prompts[1]
        assert prompts[1]["input_ids"][0, 4:6].tolist() == [17, 3]

    monkeypatch.setattr(processor_type, "__call__", _unexpected)
    monkeypatch.setattr(module, "patchify", _unexpected)
    for (order, side), target in expected.items():
        selected = [prompts[i] for i in order]
        batch = collate_qwen_rows(config, selected, device=torch.device("cpu"), padding_side=side)
        torch.testing.assert_close(batch, target, rtol=0, atol=0)
        # Even a one-row CPU selection must own its returned tensors.
        for tensor in batch.values():
            tensor.zero_()
    torch.testing.assert_close(prompts, tuple(singles), rtol=0, atol=0)


@pytest.mark.parametrize("config_type,processor_type,module", _NATIVE)
def test_custom_geometry_and_default_padding(config_type, processor_type, module):
    config = config_type(vision_config={"temporal_patch_size": 3, "spatial_merge_size": 1})
    frames = torch.randn(4, 3, 4, 12)
    video = module.Video(frames, ((0,), (1, 0))) if module is qwen3 else module.Video(frames)
    rows = (((0,),), (video, frames[0], (0, 7)))
    prompts = encode_qwen_rows(config, rows)
    for side in ("left", "right"):
        batch = collate_qwen_rows(config, prompts, device="cpu", padding_side=side)
        target = _reference(processor_type(config), rows, side)
        torch.testing.assert_close(batch, target, rtol=0, atol=0)


@pytest.mark.parametrize("config_type,processor_type,module", _NATIVE)
def test_invalid_submission_fails_before_patchifying(config_type, processor_type, module, monkeypatch):
    config = config_type()
    image = torch.ones(3, 8, 8)
    frames = torch.ones(3, 3, 8, 8)
    other = qwen3 if module is qwen25 else qwen25
    invalid = [
        None, 2, "text", [False], [-1], [config.vocab_size], *([i] for i in config.media_ids),
        torch.tensor([5]), frames, image[:, :0], image[:1], image[:, :, :4], image.byte(),
        image.to_sparse(), image.to("meta"), image * float("nan"), other.Video(frames),
        module.Video(None), module.Video(image), module.Video(frames[:0]), module.Video(frames[:, :1]),
        module.Video(frames[:, :, :, :4]), module.Video(frames.long()), module.Video(frames.to_sparse()),
        module.Video(frames.to("meta")), module.Video(frames * float("inf")),
    ]
    if module is qwen25:
        invalid.extend(qwen25.Video(frames, x) for x in (-1, float("nan"), float("inf"), 1e40, "1", None))
    else:
        invalid.extend(qwen3.Video(frames, x) for x in (
            [], [[1]], [[], [], []], 2, [1, 2], [[3], [True]], [[3], [-1]], [[], [config.image_token_id]],
        ))
    monkeypatch.setattr(module, "patchify", _unexpected)
    monkeypatch.setattr(processor_type, "__call__", _unexpected)
    for rows in (None, [], [None], [[]], [[[], ()]], [image]):
        with pytest.raises(ValueError):
            encode_qwen_rows(config, rows)
    for part in invalid:
        with pytest.raises(ValueError):
            encode_qwen_rows(config, [[image], [module.Video(frames), part]])


@pytest.mark.parametrize("config_type,processor_type,module", _NATIVE)
def test_invalid_selection(config_type, processor_type, module):
    config = config_type()
    native = processor_type(config)
    image = torch.randn(3, 8, 8)
    prompt = native([[image, module.Video(image.unsqueeze(0))]])
    # Reversing the delimiters preserves token counts and all patch shapes.
    broken_spans = dict(prompt, input_ids=prompt["input_ids"].flip(1))
    for bad in (
        None, {}, broken_spans, native([[[5]], [[6]]]), dict(prompt, attention_mask=~prompt["attention_mask"]),
        dict(prompt, input_ids=prompt["input_ids"].float()), dict(prompt, input_ids=prompt["input_ids"].to("meta")),
        dict(prompt, pixel_values=prompt["pixel_values"][:-1]), dict(prompt, video_grid_thw=torch.tensor([[2, 2, 2]])),
        dict(prompt, seconds_per_grid_ts=torch.tensor([1.])),
    ):
        with pytest.raises(ValueError):
            collate_qwen_rows(config, [prompt, bad], device="cpu")
    if module is qwen25:
        missing = {k: v for k, v in prompt.items() if k != "second_per_grid_ts"}
        with pytest.raises(ValueError, match="second_per_grid_ts"):
            collate_qwen_rows(config, [missing], device="cpu")
        with pytest.raises(ValueError):
            collate_qwen_rows(config, [dict(prompt, second_per_grid_ts=torch.tensor([-1.]))], device="cpu")
    with pytest.raises(ValueError):
        collate_qwen_rows(config, (), device="cpu")
    with pytest.raises(ValueError, match="padding"):
        collate_qwen_rows(config, [prompt], device="cpu", padding_side="middle")
    with pytest.raises(ValueError, match="Unsupported"):
        encode_qwen_rows(config.text_config, [[[5]]])
    with pytest.raises(ValueError, match="Unsupported"):
        collate_qwen_rows(config.text_config, [prompt], device="cpu")
