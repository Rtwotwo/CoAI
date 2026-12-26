"""SmolVLM2 temporal input, training and text-cache contracts.

https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct/blob/main/tokenizer_config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/processor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/processing_smolvlm.py
"""

from dataclasses import replace
import re

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.idefics3 import Idefics3Config, Idefics3ForConditionalGeneration, Idefics3Processor
from coai.models.vision_language.smolvlm import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.models.vision_language.smolvlm.configuration_smolvlm2 import smolvlm2_config
from coai.models.vision_language.smolvlm.video_smolvlm import SmolVLMVideoProcessor


class _Tokenizer:
    """Lossless ASCII fixture with one ID per special token."""

    special = ("<image>", "<fake_token_around_image>", "<global-img>", "<|im_start|>", "<end_of_utterance>")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        pieces = re.findall("|".join(map(re.escape, self.special)) + r"|[\s\S]", text)
        return [127 - self.special.index(s) if s in self.special else ord(s) for s in pieces]


def _processor(**options):
    return SmolVLMVideoProcessor(SmolVLMConfig(), _Tokenizer(), **options)


@pytest.mark.parametrize("size,side,scale,tokens,parameters", [
    ("256M", 512, 4, 64, 256_484_928),
    ("500m", 512, 4, 64, 507_482_304),
    ("2.2B", 384, 3, 81, 2_246_784_880),
])
def test_video_instruction_configs(size, side, scale, tokens, parameters, tmp_path):
    config = smolvlm2_config(size)
    assert type(config) is SmolVLMConfig and SmolVLMConfig.from_dict(config.to_dict()) == config
    config.save_pretrained(tmp_path)
    assert SmolVLMConfig.from_pretrained(tmp_path) == config
    assert (config.vision_config.image_size, config.scale_factor, config.image_seq_len) == (side, scale, tokens)
    assert config.vision_config.position_bucket_policy == "legacy"
    assert smolvlm2_config(size, position_bucket_policy="clamped").vision_config.position_bucket_policy == "clamped"
    text = config.text_config
    assert text.vocab_size == 49280 and text.max_position_embeddings == 8192
    assert (text.bos_token_id, text.eos_token_id, text.pad_token_id, config.pad_token_id) == (0, 49279, 2, 2)
    assert config.image_token_id == 49190 and not config.tie_word_embeddings
    with torch.device("meta"):
        model = SmolVLMForConditionalGeneration(config)
    assert sum(p.numel() for p in model.parameters()) == parameters


@pytest.mark.parametrize("config_cls,model_cls,processor_cls", [
    (SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor),
    (Idefics3Config, Idefics3ForConditionalGeneration, Idefics3Processor),
])
def test_valid_stride_rectangular_borders_and_prefix(config_cls, model_cls, processor_cls, tmp_path):
    # Use the release's real spatial dimensions with tiny channels and depth.
    base = config_cls()
    vision = replace(base.vision_config, image_size=384, patch_size=14, num_hidden_layers=1)
    cfg = replace(base, vision_config=vision, scale_factor=3)
    assert cfg.image_seq_len == cfg.image_tokens_for_size(381, 384) == 81
    assert cfg.image_tokens_for_size(384, 378) == 81
    with pytest.raises(ValueError, match="square"):
        cfg.image_tokens_for_size(377, 384)
    with pytest.raises(ValueError, match="scale_factor"):
        replace(cfg, vision_config=replace(vision, image_size=377))
    with pytest.raises(ValueError, match="complete patch"):
        replace(vision, image_size=13)

    model = model_cls(cfg).eval()
    proc = processor_cls(cfg)
    pixels = torch.randn(3, 381, 384, requires_grad=True)
    prompt = proc([[[1], pixels, [3]], [[1, 4]]])
    assert prompt["input_ids"].eq(cfg.image_token_id).sum(1).tolist() == [81, 0]
    assert prompt["pixel_values"].shape == (2, 1, 3, 384, 384)
    assert prompt["pixel_attention_mask"].sum() == 381 * 384
    mask = torch.ones(1, 1, 381, 384, dtype=torch.bool)
    mask[..., 318:, :] = False
    mask[..., :, 355:] = False
    rectangle = pixels[None, None]
    features = model.model.get_image_features(rectangle, mask)
    cropped = model.model.get_image_features(rectangle[..., :378, :378], mask[..., :378, :378])
    torch.testing.assert_close(features, cropped)
    features.square().mean().backward()
    assert pixels.grad[:, :378, :378].abs().sum() > 0
    assert not pixels.grad[:, 378:, :].any() and not pixels.grad[:, :, 378:].any()

    row = dict(input_ids=prompt["input_ids"][:1], pixel_values=rectangle.detach(), pixel_attention_mask=mask)
    logits, _ = model.prefill(**row)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    torch.testing.assert_close(store.prefill(row, namespace="rect").logits, logits)
    assert store.prefill(row, namespace="rect").usage.matched_images == (1,)
    model.save_pretrained(tmp_path)
    restored = model_cls.from_pretrained(tmp_path).eval()
    assert restored.config == cfg
    torch.testing.assert_close(restored.prefill(**row)[0], logits)


def test_compiled_vision_and_2_2b_video_canvas():
    cfg = smolvlm2_config("2.2b")
    proc = SmolVLMVideoProcessor(cfg)
    rgb = torch.randint(256, (1, 3, 7, 21), dtype=torch.uint8)
    clip = proc.clip(rgb, fps=1)
    assert proc.longest_edge == 1536 and clip.frames.shape == (1, 3, 384, 384)
    expected = rgb
    for size in [(512, 1536), (384, 384)]:
        expected = torch.nn.functional.interpolate(expected, size, mode="bicubic", align_corners=False, antialias=True)
    torch.testing.assert_close(clip.frames, expected.float() / 127.5 - 1)
    base = SmolVLMConfig()
    vision = replace(base.vision_config, image_size=384, patch_size=14, num_hidden_layers=1)
    tiny = replace(base, vision_config=vision, scale_factor=3)
    tower = SmolVLMForConditionalGeneration(tiny).model.vision_model.eval()
    assert tower.embeddings.position_embedding.num_embeddings == 729
    with torch.no_grad():
        compiled = torch.compile(tower, backend="eager")
        result = compiled(clip.frames).last_hidden_state
        assert result.shape[1] == 729
        torch.testing.assert_close(result, tower(clip.frames[..., :378, :378]).last_hidden_state)


def test_sampling_boundaries_duplicate_removal_and_subsecond_metadata():
    proc = _processor(max_frames=4)
    assert proc.sample_indices(1, fps=30) == (0,)
    assert proc.sample_indices(25, fps=10) == (0, 24)  # round(2.5) is even
    assert proc.sample_indices(60, fps=10) == (0, 19, 39, 59)
    assert proc.sample_indices(61, fps=10) == (10, 23, 37, 51)
    assert proc.sample_indices(3, fps=0.5) == (0, 1, 2)
    rgb = torch.arange(61, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 7, 15)
    clip = proc.clip(rgb, fps=10)
    assert clip.timestamps == (1., 2.3, 3.7, 5.1)
    torch.testing.assert_close(clip.frames[:, 0, 0, 0], torch.tensor([10, 23, 37, 51]) / 127.5 - 1.)
    sampled = proc.clip(rgb[:2], fps=2, frames_indices=(1, 125), total_num_frames=130)
    assert sampled.timestamps == (.5, 62.5) and "0:01:02" in sampled.intro
    assert proc.clip(rgb[:2], do_sample_frames=False).timestamps == (0., 1 / 24)
    many = _processor().clip(rgb[:21], fps=1)
    assert "twenty-one frames" in many.intro


def test_exact_delimiters_interleaved_clips_images_and_left_padded_answers():
    proc = _processor(longest_edge=16)
    frames = torch.stack([torch.full((3, 16, 16), n, dtype=torch.uint8) for n in (17, 53, 111, 255)])
    a = proc.clip(frames[:2], fps=2, duration=65.9, frames_indices=[0, 127])
    b = proc.clip(frames[3:], fps=1)
    rows = [[a, "then", frames[2], b, "what?"], [frames[3], "name"], ["plain"]]
    batch = proc.chat(rows, answers=["yes", "no", "x"])
    view = "<fake_token_around_image><global-img>" + "<image>" * 4 + "<fake_token_around_image>"
    expected = [
        "<|im_start|>User: You are provided the following series of two frames from a 0:01:05 [H:MM:SS] video.\n"
        f"\nFrame from 00:00:{view}\nFrame from 01:03:{view}\n\nthen{view}"
        "You are provided the following series of one frames from a 0:00:01 [H:MM:SS] video.\n"
        f"\nFrame from 00:00:{view}\n\nwhat?",
        f"<|im_start|>User:{view}name",
        "<|im_start|>User: plain",
    ]
    for i, (prompt, answer) in enumerate(zip(expected, ("yes", "no", "x"))):
        start = proc.tokenizer.encode(prompt + "<end_of_utterance>\nAssistant:", add_special_tokens=False)
        tail = proc.tokenizer.encode(f" {answer}<end_of_utterance>\n", add_special_tokens=False)
        assert batch["input_ids"][i, batch["attention_mask"][i]].tolist() == start + tail
        assert batch["labels"][i, :-len(tail)].eq(-100).all()
        assert batch["labels"][i, -len(tail):].tolist() == tail
    torch.testing.assert_close(batch["pixel_values"][0], frames.float() / 127.5 - 1)
    assert batch["pixel_attention_mask"].sum((1, 2, 3)).tolist() == [1024, 256, 0]
    assert not batch["pixel_values"][1, 1:].any()


def test_raw_still_detail_views_before_global_and_video():
    proc = _processor(longest_edge=32)
    still = torch.zeros(3, 16, 32, dtype=torch.uint8)
    still[:, :, 16:] = 255
    views = proc.views(still)
    assert (views.rows, views.columns) == (1, 2)
    assert views.pixels[0].eq(-1).all() and views.pixels[1].eq(1).all()
    clip = proc.clip(still[None], fps=1)
    batch = proc.chat([[still, clip, still]])
    assert batch["input_ids"].eq(127).sum() == 7 * 4
    torch.testing.assert_close(batch["pixel_values"][0], torch.cat((views.pixels, clip.frames, views.pixels)))


def test_temporal_order_training_and_cached_text_only_continuation():
    torch.manual_seed(153)
    proc = _processor()
    model = SmolVLMForConditionalGeneration(proc.config).eval()
    frames = torch.randn(3, 3, 16, 16, requires_grad=True)
    clip = proc.clip(frames, fps=1)
    rows = [[clip, "order?"], [proc.clip(frames[:1], fps=1), "short"]]
    prompt = proc.chat(rows)
    reverse = proc.chat([[proc.clip(frames.flip(0), fps=1), "order?"], rows[1]])
    assert torch.equal(prompt["input_ids"], reverse["input_ids"])
    last, cache = model.prefill(**prompt)
    reversed_last, _ = model.prefill(**reverse)
    assert not torch.equal(last[0], reversed_last[0])
    torch.testing.assert_close(last[1], reversed_last[1])
    suffix = torch.tensor([[7, 8], [9, 10]])
    keys = torch.cat((prompt["attention_mask"], torch.ones_like(suffix, dtype=torch.bool)), dim=1)
    with torch.no_grad():
        full = model(**dict(prompt, input_ids=torch.cat((prompt["input_ids"], suffix), 1), attention_mask=keys))
    calls = []
    hook = model.model.vision_model.register_forward_hook(lambda *_: calls.append(True))
    try:
        scores, extended = model.decode(suffix, cache, attention_mask=keys,
                                        cache_position=torch.arange(cache.length, cache.length + 2))
    finally:
        hook.remove()
    assert not calls and extended.length == cache.length + 2
    torch.testing.assert_close(last, full[:, -3], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(scores, full[:, -2:], atol=2e-6, rtol=2e-5)
    assert torch.equal(extended.next_position, keys.sum(1))
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.full_like(suffix, 127), cache)
    loss = model.train().loss(**proc.chat(rows, answers=["yes", "no"]))
    loss.backward()
    assert torch.isfinite(loss) and (frames.grad.abs().sum((1, 2, 3)) > 0).all()
    assert model.model.connector.modality_projection.proj.weight.grad.abs().sum() > 0


def test_invalid_video_or_timing_cannot_drop_frames():
    proc = _processor()
    frames = torch.zeros(2, 3, 10, 12, dtype=torch.uint8)
    for options in ({}, {"fps": 0}, {"fps": 2, "duration": float("nan")},
                    {"frames_indices": [2, 1]}, {"frames_indices": [1]},
                    {"frames_indices": [0, 3], "total_num_frames": 3}):
        with pytest.raises(ValueError):
            proc.clip(frames, **options)
    with pytest.raises(ValueError, match="RGB"):
        proc.clip(frames[:, :2], fps=2)
    with pytest.raises(ValueError, match="timing"):
        proc([[frames]])
    with pytest.raises(ValueError, match="size"):
        smolvlm2_config("8b")
