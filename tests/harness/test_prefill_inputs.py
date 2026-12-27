"""Compare packed prefill with independent native processor and model calls.

The reference layouts and logits come directly from the CoAI model families.
https://github.com/Rtwotwo/CoAI/tree/dfe41a9/src/coai/models/vision_language
"""

from dataclasses import replace

import pytest
import torch

from coai.harness.prefill_inputs import PREFILL_FAMILIES, collate_prompts, encode_prompts
from coai.models import (
    AutoConfig, AutoModelForImageTextToText, Idefics3Processor, InternVLProcessor, Llama4Processor,
    LlavaNextProcessor, LlavaProcessor, Ministral3Processor, Mistral3Processor, Qwen2_5_VLProcessor,
    Qwen3VLProcessor, SmolVLMProcessor,
)


_NATIVE = {
    "llama4": Llama4Processor,
    "llava": LlavaProcessor,
    "internvl": InternVLProcessor,
    "qwen3_vl": Qwen3VLProcessor,
    "qwen2_5_vl": Qwen2_5_VLProcessor,
    "smolvlm": SmolVLMProcessor,
    "idefics3": Idefics3Processor,
    "mistral3": Mistral3Processor,
    "ministral3_vl": Ministral3Processor,
    "llava_next": LlavaNextProcessor,
}


def _rows(family):
    # The tallest and widest Pixtral canvases belong to different requests.
    sizes = [(8, 16), (16, 24), (32, 8)]
    if family == "llava":
        sizes = [(16, 16)] * 3
    elif family in ("idefics3", "smolvlm"):
        sizes = [(15, 8), (8, 16), (16, 13)]
    elif family == "llava_next":
        sizes = [(16, 32), (32, 32), (48, 16)]  # Three, five and four tiles.
    a, b, c = [torch.rand(3, h, w) for h, w in sizes]
    if family == "llava_next":
        c.zero_()  # A zero-valued image still owns its tiles.
    return [[[5, 0, 11]], [[4], a, [5, 7], b, [8]], [[22]], [c]]


def test_supported_families():
    assert isinstance(PREFILL_FAMILIES, tuple)
    assert set(PREFILL_FAMILIES) == _NATIVE.keys()


@pytest.mark.parametrize("family,processor_type", _NATIVE.items())
def test_singleton_encoding_and_reordered_prefill(family, processor_type, monkeypatch):
    config = AutoConfig.for_model(family)
    rows = _rows(family)
    native = processor_type(config)
    reference = [native([row], device="cpu") for row in rows]
    model = AutoModelForImageTextToText.from_config(config).eval()
    singles = [model.prefill(**prompt) for prompt in reference]

    # Count calls independently of the harness registry. Repeated selections
    # must never invoke the processor again, even for a smaller output canvas.
    calls = []
    original = processor_type.__call__

    def counted(self, requests, **kwargs):
        calls.append(len(requests))
        return original(self, requests, **kwargs)

    orders = [(2, 3, 0, 1, 3), (3, 0), (0, 2), (1,)]
    with monkeypatch.context() as patch:
        patch.setattr(processor_type, "__call__", counted)
        prompts = encode_prompts(config, rows)
        assert isinstance(prompts, tuple)
        assert len(prompts) == len(rows)
        batches = [collate_prompts(config, [prompts[i] for i in order], device="cpu") for order in orders]
    assert calls == [1] * len(rows)
    for prompt, expected in zip(prompts, reference, strict=True):
        torch.testing.assert_close(prompt, expected, atol=0, rtol=0)
        assert prompt["attention_mask"].all()
        assert all(t.device.type == "cpu" for t in prompt.values())

    for order, batch in zip(orders, batches, strict=True):
        expected = native([rows[i] for i in order], device="cpu")
        assert batch.keys() == expected.keys()
        # Native processors left-pad text by default. Media layouts must
        # match exactly, including empty rows, tile padding and pixel masks.
        for key in expected.keys() - {"input_ids", "attention_mask"}:
            torch.testing.assert_close(batch[key], expected[key], atol=0, rtol=0)
        ids, mask = batch["input_ids"], batch["attention_mask"]
        assert ids.shape == mask.shape == expected["input_ids"].shape
        assert mask.dtype == torch.bool
        logits, cache = model.prefill(**batch)
        assert torch.equal(cache.key_mask, mask)
        for j, owner in enumerate(order):
            visible = reference[owner]["input_ids"][0]
            length = len(visible)
            assert torch.equal(ids[j, :length], visible)
            assert torch.equal(mask[j], torch.arange(ids.size(1)) < length)
            assert torch.equal(ids[j, length:], expected["input_ids"][j, ~expected["attention_mask"][j]])
            single_logits, single_cache = singles[owner]
            torch.testing.assert_close(logits[j], single_logits[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(cache.next_position[j], single_cache.next_position[0])


@pytest.mark.parametrize("family", ["llama4", "llava", "internvl", "mistral3", "ministral3_vl", "llava_next"])
def test_raw_rgb_views_survive_reordering(family):
    if family not in ("llama4", "internvl"):
        pytest.importorskip("PIL.Image")
        pytest.importorskip("numpy")
    config = AutoConfig.for_model(family)
    a, b, c = [torch.randint(256, (3, h, w), dtype=torch.uint8) for h, w in ((7, 19), (27, 14), (31, 33))]
    rows = [[a, b, [5]], [[4], c], [[6]]]
    prompts = encode_prompts(config, rows)
    batch = collate_prompts(config, prompts[::-1], device="cpu")
    native = _NATIVE[family](config)(rows[::-1], device="cpu")
    torch.testing.assert_close(batch["pixel_values"], native["pixel_values"], atol=0, rtol=0)
    if "image_sizes" in native:
        assert torch.equal(batch["image_sizes"], native["image_sizes"])
    for ids, valid, ref, mask in zip(batch["input_ids"], batch["attention_mask"],
                                      native["input_ids"], native["attention_mask"], strict=True):
        assert torch.equal(ids[valid], ref[mask])


@pytest.mark.parametrize("family", _NATIVE)
def test_missing_or_unexpected_media_never_disappears(family):
    config = AutoConfig.for_model(family)
    text, images, _, other = encode_prompts(config, _rows(family))
    missing = {k: images[k] for k in ("input_ids", "attention_mask")}
    with pytest.raises(ValueError):
        collate_prompts(config, [text, missing, other], device="cpu")
    for key in images.keys() - {"input_ids", "attention_mask"}:
        partial = {k: v for k, v in images.items() if k != key}
        with pytest.raises(ValueError):
            collate_prompts(config, [other, partial], device="cpu")
    with pytest.raises(ValueError):
        collate_prompts(config, [text, dict(images, pixel_values_videos=torch.ones(1))], device="cpu")
    with pytest.raises(ValueError):
        collate_prompts(config, [dict(images, **text), other], device="cpu")
    with pytest.raises(ValueError):
        collate_prompts(config, [dict(images, pixel_values=images["pixel_values"][:-1]), other], device="cpu")


def test_reject_invalid_cpu_rows_and_unsupported_families():
    config = AutoConfig.for_model("llava")
    for rows in (
        [], [[]], [[[]]], [[1]], [["text"]], [[[True]]], [[[-1]]], [[[config.vocab_size]]],
        [[[config.image_token_id]]], [[torch.tensor([5])]], [[torch.rand(1, 3, 16, 16)]],
        [[torch.empty(3, 0, 16)]], [[torch.ones(3, 16, 16, dtype=torch.long)]],
        [[torch.empty(3, 16, 16, device="meta")]],
    ):
        with pytest.raises(ValueError):
            encode_prompts(config, rows)
    unsupported = AutoConfig.for_model("mllama")
    with pytest.raises(ValueError, match="Unsupported"):
        encode_prompts(unsupported, [[[4]]])
    with pytest.raises(ValueError, match="Unsupported"):
        collate_prompts(unsupported, encode_prompts(config, [[[4]]]), device="cpu")
    for family in ("qwen3_vl", "qwen2_5_vl"):
        with pytest.raises(ValueError, match="finite"):
            encode_prompts(AutoConfig.for_model(family), [[torch.full((3, 8, 16), float("nan"))]])
    for family in ("idefics3", "smolvlm"):
        with pytest.raises(ValueError, match="tokenizer"):
            encode_prompts(AutoConfig.for_model(family), [[torch.zeros(3, 8, 16, dtype=torch.uint8)]])


def test_collation_requires_unpadded_cpu_singletons():
    config = AutoConfig.for_model("llava")
    prompt, = encode_prompts(config, [[[5, 6]]])
    for prompts in (
        [], [{}], [dict(prompt, attention_mask=torch.tensor([[True, False]]))],
        [dict(prompt, input_ids=prompt["input_ids"].to("meta"))],
        [dict(prompt, attention_mask=prompt["attention_mask"].long())],
        [LlavaProcessor(config)([[[5]], [[6]]])],
    ):
        with pytest.raises(ValueError):
            collate_prompts(config, prompts, device="cpu")


def test_native_padding_policy_and_visible_pad_ids():
    config = AutoConfig.for_model("qwen3_vl")
    config = replace(config, text_config=replace(config.text_config, pad_token_id=17))
    prompts = encode_prompts(config, [[[17]], [[4, 5]]])
    batch = collate_prompts(config, prompts, device=torch.device("cpu"))
    assert batch["input_ids"].tolist() == [[17, 17], [4, 5]]
    assert batch["attention_mask"].tolist() == [[True, False], [True, True]]
    config = AutoConfig.for_model("llava", pad_token_id=None)
    prompts = encode_prompts(config, [[[5]], [[6, 8]]])
    assert collate_prompts(config, prompts[:1], device="cpu")["input_ids"].tolist() == [[5]]
    with pytest.raises(ValueError, match="pad_token_id"):
        collate_prompts(config, prompts, device="cpu")
