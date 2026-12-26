"""Offline coverage of LLaVA-NeXT-Video geometry, conversion and frame reuse.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json
https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/model.safetensors.index.json
"""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai.models.vision_language.llava_next_video import (
    LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration, LlavaNextVideoModel, LlavaNextVideoProcessor,
)
from coai.models.vision_language.llava_next_video.video import LlavaNextVideoPooler


def test_published_profile_and_sparse_metadata():
    """Check legacy linear scaling, marker assignments and the 7B parameter budget."""
    config = LlavaNextVideoConfig.released("7b")
    assert config.model_type == "llava_next_video"
    assert config.media_ids == (32001, 32000)
    assert config.vocab_size == 32064 and config.pad_token_id == 0
    assert config.video_tokens_per_frame == 144 and config.image_seq_length == 576
    assert config.spatial_pool_out_channels == 1024 and config.spatial_pool_mode == "average"
    assert config.text_config.rope_scaling == {"type": "linear", "factor": 2.5}
    assert config.text_config.max_position_embeddings == 4096
    upstream = config.to_transformers_dict()
    assert upstream["architectures"] == ["LlavaNextVideoForConditionalGeneration"]
    upstream["text_config"] = dict(model_type="llama", vocab_size=32064, pad_token_id=0, rms_norm_eps=1e-5,
                                   max_position_embeddings=4096, rope_scaling={"type": "linear", "factor": 2.5})
    upstream.pop("pad_token_id")
    assert LlavaNextVideoConfig.from_dict(upstream) == config
    with torch.device("meta"):
        model = LlavaNextVideoForConditionalGeneration(config)
    assert all(param.is_meta for param in model.parameters())
    assert len(model.state_dict()) == 687
    assert sum(param.numel() for param in model.parameters()) * 2 == 14_126_862_336


@pytest.mark.parametrize("mode,expected", [("average", [3, 5, 13, 15]), ("max", [6, 8, 16, 18])])
def test_two_dimensional_windows_discard_incomplete_edges(mode, expected):
    """Pool a five-by-five patch grid and verify row-major raster order by hand."""
    base = LlavaNextVideoConfig()
    cfg = replace(base, vision_config=replace(base.vision_config, image_size=20),
                  image_grid_pinpoints=None, spatial_pool_mode=mode)
    patches = torch.arange(25.).reshape(1, 25, 1)
    out = LlavaNextVideoPooler(cfg)(torch.cat([patches, patches + 30]))
    assert cfg.video_tokens_per_frame == 4
    assert out[:, :, 0].tolist() == [expected, [x + 30 for x in expected]]


@pytest.fixture
def stack():
    """Create deterministic model inputs with ragged clips and a non-square image."""
    torch.manual_seed(31)
    cfg = LlavaNextVideoConfig()
    return (LlavaNextVideoForConditionalGeneration(cfg).eval(), LlavaNextVideoProcessor(cfg),
            torch.randn(3, 11, 28), torch.randn(3, 3, 16, 16), torch.randn(1, 3, 16, 16))


@torch.no_grad()
def test_ragged_clips_padding_and_frame_replay(stack):
    """Reassemble reordered frames from arbitrary batches without encoding padding."""
    model, processor, image, a, b = stack
    batch = processor([[[1], a, b, image, [6]], [[1], b, [7]], [[1, 2]]])
    assert batch["video_frame_counts"].tolist() == [3, 1, 1]
    assert batch["input_ids"].eq(model.config.video_token_id).sum(1).tolist() == [16, 4, 0]
    assert batch["input_ids"].eq(model.config.image_token_id).sum(1).tolist() == [52, 0, 0]
    videos = batch.pop("pixel_values_videos")
    videos[1:, 1:] = float("nan")
    pixels = batch.pop("pixel_values")
    calls = []
    with model.vision_tower.register_forward_hook(lambda m, args, out: calls.append(len(out))):
        output = model.inspect(**batch, pixel_values=pixels, pixel_values_videos=videos)
    assert calls == [3, 5] and output.logits.isfinite().all()
    flat = torch.cat((a, b, b))
    unique = model.encode_video_frames(torch.cat((b, a.flip(0))))
    replay = unique[[3, 2, 1, 0, 0]]
    torch.testing.assert_close(replay, model.model.encode_video_frames(flat))
    torch.testing.assert_close(replay.flatten(0, 1), output.video_hidden_states)
    blocks = model.get_video_features(videos, batch["video_frame_counts"])
    assert [tuple(x.shape) for x in blocks] == [(3, 4, 32), (1, 4, 32), (1, 4, 32)]
    for extra in (dict(pixel_values_videos=flat), dict(video_hidden_states=replay),
                  dict(video_hidden_states=blocks), dict(video_hidden_states=output.video_hidden_states)):
        actual = model(**batch, image_hidden_states=output.image_hidden_states, **extra)
        torch.testing.assert_close(actual, output.logits, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_planned_suffix_and_text_decode(stack):
    """Append raw or projected media to text KV and compare with a complete forward."""
    model, processor, image, a, b = stack
    prefix = processor([[[1, 3, 4]]])
    suffix = processor([[a, image, b, [5]]])
    complete = processor([[[1, 3, 4], a, image, b, [5, 6, 7]]])
    expected = model(**complete)
    _, cache = model.prefill(**prefix)
    raw = model.prefill_suffix(suffix, cache)
    projected = dict(suffix)
    projected.pop("pixel_values_videos")
    projected["video_hidden_states"] = raw.video_hidden_states
    projected.pop("pixel_values")
    projected["image_hidden_states"] = raw.image_hidden_states
    calls = []
    with model.vision_tower.register_forward_hook(lambda m, args, out: calls.append(len(out))):
        reused = model.prefill_suffix(projected, cache)
        torch.testing.assert_close(reused.last_hidden_state, raw.last_hidden_state)
        decoded, extended = model.decode(torch.tensor([[6, 7]]), reused.past_key_values)
        torch.testing.assert_close(decoded, expected[:, -2:], atol=1e-6, rtol=1e-5)
        assert cache.length == 3 and extended.length == expected.size(1)
        for marker in model.config.media_ids:
            with pytest.raises(ValueError, match="text only"):
                model.decode(torch.tensor([[marker]]), cache)
    assert not calls


def test_supervision_and_raw_video(stack):
    """Mask both marker types and backpropagate through the resized frame stack."""
    model, processor, image, _, _ = stack
    raw = torch.zeros(2, 3, 13, 27, dtype=torch.uint8)
    frames = processor.preprocess_video(raw)
    assert frames.shape == (2, 3, 16, 16)
    torch.testing.assert_close(frames[0, 0], torch.full_like(frames[0, 0], -0.48145466 / 0.26862954))
    clip = torch.randn(2, 3, 13, 27, requires_grad=True)
    batch = processor([[[1], image, [4], clip, [5]]], answers=[[9, 2]])
    assert batch.pop("labels").ne(-100).sum() == 2
    ids = batch["input_ids"]
    labels = ids.masked_fill(torch.isin(ids, ids.new_tensor(model.config.media_ids)), -100)
    logits = model(**batch)
    expected = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    actual = model.loss(**batch, labels=ids, vocab_chunk_size=19, token_chunk_size=2)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert clip.grad.flatten(1).norm(dim=1).gt(0).all()
    assert model.model.image_newline.grad.norm() > 0


def test_invalid_markers_and_geometry(stack):
    """Reject malformed media before they can silently shift unrelated prompt slots."""
    model, processor, _, a, _ = stack
    cfg = model.config
    for options in (dict(video_token_index=cfg.image_token_id), dict(video_token_index=0),
                    dict(spatial_pool_mode="sum"), dict(spatial_pool_stride=0), dict(spatial_pool_stride=5),
                    dict(spatial_pool_mode="conv", spatial_pool_out_channels=7),
                    dict(spatial_pool_mode="conv", vision_feature_layer=(0, -1))):
        with pytest.raises(ValueError):
            replace(cfg, **options)
    for marker in cfg.media_ids:
        with pytest.raises(ValueError):
            processor([[[1, marker]]])
    ids = processor([[a]])["input_ids"]
    split = torch.cat((ids[:, :4], torch.tensor([[5]]), ids[:, 4:]), 1)
    for bad in (split, ids.reshape(2, -1)):
        with pytest.raises(ValueError, match="contiguous"):
            model(bad, pixel_values_videos=a[None])
    with pytest.raises(ValueError, match="marker count"):
        model(ids[:, 1:], pixel_values_videos=a)
    with pytest.raises(ValueError, match="masked"):
        model(ids, pixel_values_videos=a, attention_mask=torch.arange(ids.size(1))[None] > 0)
    with pytest.raises(ValueError, match="require pixels"):
        model(ids)
    with pytest.raises(ValueError, match="Choose"):
        model(ids, pixel_values_videos=a, video_hidden_states=model.encode_video_frames(a))
    with pytest.raises(ValueError, match="projected video"):
        model(ids, video_hidden_states=torch.randn(3, 5, 32))
    for counts in ([2], [0, 3], [True, 2], torch.tensor([3.])):
        with pytest.raises(ValueError):
            model(ids, pixel_values_videos=a, video_frame_counts=counts)
    with pytest.raises(ValueError, match="CLIP pixels"):
        model.encode_video_frames(a[None])


@torch.no_grad()
def test_text_generation_suppresses_both_markers(stack):
    """Force both visual scores above every text score during greedy decoding."""
    model, processor, _, _, _ = stack
    prompt = processor([[[1, 3, 4]], [[1, 6]]])

    def prefer_media(module, args, logits):
        """Make the first two candidates invalid and leave one winning text ID."""
        logits[..., 9] = 100
        logits[..., model.config.image_token_id] = 200
        logits[..., model.config.video_token_id] = 300

    with model.lm_head.register_forward_hook(prefer_media):
        generated = model.train().generate(**prompt, max_new_tokens=3, eos_token_id=[])
    assert generated[:, -3:].eq(9).all() and model.training


@pytest.mark.parametrize("mode", ["average", "conv"])
@torch.no_grad()
def test_strict_legacy_and_local_loading(mode, tmp_path):
    """Round-trip both checkpoint layouts and reject duplicate or missing parameters."""
    cfg = LlavaNextVideoConfig(spatial_pool_mode=mode)
    model = LlavaNextVideoForConditionalGeneration(cfg).eval()
    prompt = LlavaNextVideoProcessor(cfg)([[[1], torch.randn(2, 3, 16, 16), [7]]])
    expected = model(**prompt)
    model.save_pretrained(tmp_path)
    restored = LlavaNextVideoForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.config == cfg
    torch.testing.assert_close(restored(**prompt), expected)
    base = LlavaNextVideoModel.from_state_dict(cfg, model.model.state_dict())
    torch.testing.assert_close(model.lm_head(base(**prompt)), expected)
    legacy = {}
    for key, value in model.state_dict().items():
        if key.startswith("model.language_model."):
            key = key.replace("model.language_model.", "language_model.model.")
        elif key.startswith("lm_head."):
            key = "language_model." + key
        else:
            key = key.removeprefix("model.")
        legacy[key] = value
    converted = LlavaNextVideoForConditionalGeneration.from_state_dict(cfg, legacy)
    torch.testing.assert_close(converted(**prompt), expected)
    with pytest.raises(ValueError, match="Duplicate"):
        LlavaNextVideoForConditionalGeneration.from_state_dict(cfg, {**legacy, "model.image_newline": legacy["image_newline"]})
    legacy.pop("image_newline")
    with pytest.raises(RuntimeError, match="Missing key"):
        LlavaNextVideoForConditionalGeneration.from_state_dict(cfg, legacy)


def test_sharded_tied_checkpoint(tmp_path):
    """Restore a tied multimodal head and projected convolution from sharded safetensors."""
    pytest.importorskip("safetensors")
    cfg = LlavaNextVideoConfig(tie_word_embeddings=True, spatial_pool_mode="conv", attention_backend="sdpa")
    model = LlavaNextVideoForConditionalGeneration(cfg).eval()
    model.save_safetensors(tmp_path, max_shard_bytes=32768)
    restored = LlavaNextVideoForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.lm_head.weight is restored.embedding.weight
    assert restored.config == cfg
    clip = torch.randn(2, 3, 16, 16)
    torch.testing.assert_close(restored.encode_video_frames(clip), model.encode_video_frames(clip))
