"""Check Qwen3.5 request geometry and replay against the real hybrid prefix cache.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
"""

from dataclasses import replace
import random
from types import SimpleNamespace

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.harness.hybrid_workload import HybridRequest, build_hybrid_workload
from coai.models.vision_language.qwen3_5_vl import Qwen3_5Config, Qwen3_5ForConditionalGeneration


NAMES = (
    "first", "repeat", "suffix_edit", "mid_fork", "video", "video_repeat",
    "timestamp_edit", "short_images", "image_change", "other_namespace", "revisit",
)


def _fixture(config):
    """Expose only input geometry and device, even for the released checkpoint."""
    return SimpleNamespace(config=config, embedding=torch.nn.Embedding(1, 1))


def _one_edit(original, edited, column):
    assert original.keys() == edited.keys()
    for key in original.keys() - {"input_ids"}:
        assert edited[key] is original[key]
    changes = (original["input_ids"] != edited["input_ids"]).nonzero()
    assert changes.tolist() == [[0, column]]


@pytest.mark.parametrize("length", [16, 37, 1024])
def test_order_sharing_and_exact_text_overlap(length):
    trace = build_hybrid_workload(_fixture(Qwen3_5Config()), context_tokens=length)
    assert isinstance(trace, tuple) and all(isinstance(r, HybridRequest) for r in trace)
    assert tuple(r.name for r in trace) == NAMES
    assert [r.namespace for r in trace] == ["main"] * 9 + ["isolated", "main"]
    assert all(r.answer is trace[0].answer for r in trace)
    p = {r.name: r.prompt for r in trace}
    first, short = p["first"], p["short_images"]
    assert first is p["repeat"] is p["revisit"]
    assert p["video"] is p["video_repeat"]
    assert short is p["other_namespace"]
    assert first["pixel_values"] is short["pixel_values"] is p["video"]["pixel_values"]
    assert first["input_ids"].shape == (1, 14 + length + 3)
    assert short["input_ids"].shape == (1, 17)
    assert torch.equal(first["input_ids"][:, :14], short["input_ids"][:, :14])
    assert torch.equal(first["input_ids"][:, -3:], short["input_ids"][:, -3:])
    _one_edit(first, p["suffix_edit"], 14 + length + 2)
    _one_edit(first, p["mid_fork"], 14 + length // 2)


def test_video_timestamps_and_same_grid_image_change():
    cfg = Qwen3_5Config()
    p = {r.name: r.prompt for r in build_hybrid_workload(_fixture(cfg))}
    video, short, changed = p["video"], p["short_images"], p["image_change"]
    image, frame, start, end = cfg.media_ids
    left = [start] + [image] * 6 + [end]
    right = [start] + [image] * 4 + [end]
    group = [start, frame, frame, end]
    ids = video["input_ids"][0].tolist()
    earlier, later = ids[8], ids[13]
    assert earlier != later and {earlier, later}.isdisjoint(cfg.media_ids)
    assert ids[:-3] == left + [earlier] + group + [later] + group + right
    assert short["input_ids"][0].tolist() == left + right + ids[-3:]
    assert video["video_grid_thw"].tolist() == [[2, 2, 4]]
    _one_edit(video, p["timestamp_edit"], 13)

    for key in short.keys() - {"pixel_values"}:
        assert changed[key] is short[key]
    assert short["image_grid_thw"].tolist() == [[1, 4, 6], [1, 4, 4]]
    original, replacement = short["pixel_values"], changed["pixel_values"]
    assert not torch.equal(original[:24], replacement[:24])
    assert torch.equal(original[24:], replacement[24:])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_device_geometry_and_no_answer_or_control_leakage(device):
    base = Qwen3_5Config()
    text = replace(base.text_config, vocab_size=32, pad_token_id=1, bos_token_id=3, eos_token_id=[5, 7])
    vision = replace(base.vision_config, in_channels=1, patch_size=3,
                     spatial_merge_size=1, temporal_patch_size=3)
    cfg = replace(base, text_config=text, vision_config=vision, image_token_id=0, video_token_id=2,
                  vision_start_token_id=4, vision_end_token_id=6)
    model = Qwen3_5ForConditionalGeneration(cfg).to(device=device, dtype=torch.float64)
    for request in build_hybrid_workload(model):
        prompt, answer = request.prompt, request.answer
        ids, mask = prompt["input_ids"], prompt["attention_mask"]
        assert ids.ndim == 2 and ids.size(0) == 1 and ids.dtype == torch.long
        assert mask.shape == ids.shape and mask.dtype == torch.bool and mask.all()
        assert answer.shape == (1, 3) and answer.dtype == torch.long
        assert all(t.device == model.embedding.weight.device for t in (*prompt.values(), answer))
        assert set(answer.flatten().tolist()) <= set(range(8, 32))
        assert set(ids.flatten().tolist()) <= set(cfg.media_ids) | set(range(8, 32))
        assert not torch.isin(ids, answer).any()
        expected = {"input_ids", "attention_mask", "image_grid_thw", "pixel_values"}
        assert prompt["image_grid_thw"].tolist() == [[1, 2, 3], [1, 2, 2]]
        assert prompt["pixel_values"].shape == (10, 27)
        if "video_grid_thw" in prompt:
            expected.update(("video_grid_thw", "pixel_values_videos"))
            assert prompt["video_grid_thw"].tolist() == [[2, 1, 2]]
            assert prompt["pixel_values_videos"].shape == (4, 27)
        assert prompt.keys() == expected
        for key in ("pixel_values", "pixel_values_videos"):
            if key in prompt:
                pixels = prompt[key]
                assert pixels.dtype == torch.float32 and pixels.abs().max() <= 1


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_private_rng_and_fixed_media_across_length_sweeps(device):
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config()).to(device)
    python_state = random.getstate()
    cpu_state = torch.get_rng_state()
    if device == "cuda":
        cuda_state = torch.cuda.get_rng_state()
    original = build_hybrid_workload(model)
    repeat = build_hybrid_workload(model, context_tokens=256, seed=35)
    alternate = build_hybrid_workload(model, seed=36)
    longer = build_hybrid_workload(model, context_tokens=513)
    assert python_state == random.getstate()
    assert torch.equal(cpu_state, torch.get_rng_state())
    if device == "cuda":
        assert torch.equal(cuda_state, torch.cuda.get_rng_state())
    for a, b in zip(original, repeat, strict=True):
        assert (a.name, a.namespace) == (b.name, b.namespace)
        torch.testing.assert_close(a.prompt, b.prompt, atol=0, rtol=0)
        assert torch.equal(a.answer, b.answer)
    for key in ("input_ids", "pixel_values"):
        assert not torch.equal(original[0].prompt[key], alternate[0].prompt[key])
    torch.testing.assert_close(original[4].prompt, longer[4].prompt, atol=0, rtol=0)
    key = "pixel_values_videos"
    assert not torch.equal(original[4].prompt[key], alternate[4].prompt[key])


def test_released_geometry_without_weights():
    cfg = Qwen3_5Config.released()
    length = cfg.text_config.max_position_embeddings - 15
    trace = build_hybrid_workload(_fixture(cfg), context_tokens=length)
    assert trace[0].prompt["input_ids"].shape == (1, length + 17)
    assert trace[0].prompt["pixel_values"].shape == (40, 1536)
    assert trace[4].prompt["pixel_values_videos"].shape == (16, 1536)
    assert all(r.prompt["input_ids"].size(1) <= 27 for r in trace[4:-1])


def test_moe_processor():
    moe = pytest.importorskip("coai.models.vision_language.qwen3_5_moe_vl")
    cfg = moe.Qwen3_5MoeConfig()
    model = moe.Qwen3_5MoeForConditionalGeneration(cfg).eval()
    trace = build_hybrid_workload(model, context_tokens=16)
    assert tuple(r.name for r in trace) == NAMES
    for request in (trace[0], trace[4]):
        _, cache = model.prefill(**request.prompt)
        scores, _ = model.decode(request.answer, cache)
        assert scores.shape == (1, 3, cfg.vocab_size) and scores.isfinite().all()


def test_cache_matches_and_full_answer_at_position_limit():
    base = Qwen3_5Config()
    cfg = replace(base, text_config=replace(base.text_config, max_position_embeddings=31))
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    store = MultimodalPrefixCache(model, block_size=4, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    usage = {}
    for request in build_hybrid_workload(model, context_tokens=16):
        result = store.prefill(request.prompt, namespace=request.namespace)
        usage[request.name] = result.usage
        scores, end = model.decode(request.answer, result.cache)
        assert scores.shape == (1, 3, cfg.vocab_size)
        if request.name == "first":
            assert end.next_position.tolist() == [31]
    # A suffix edit loses the last partial block. The middle fork retains
    # both images and exactly two full text blocks. Video groups are atomic.
    assert [u.matched_tokens[0] for u in usage.values()] == [0, 33, 30, 22, 8, 27, 9, 14, 0, 0, 33]
    assert usage["timestamp_edit"].matched_videos == (0,)
    assert usage["timestamp_edit"].projected_hits == 2
    assert usage["image_change"].projected_hits == usage["image_change"].projected_misses == 1
    assert usage["other_namespace"].projected_hits == 0
    assert usage["other_namespace"].projected_misses == 2
    with pytest.raises(ValueError, match="context_tokens.*maximum 16"):
        build_hybrid_workload(model, context_tokens=17)


def test_revisit_recomputes_after_eviction():
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config()).eval()
    trace = build_hybrid_workload(model, context_tokens=16)
    # Fit the first path exactly, so any new leaf must displace a checkpoint.
    probe = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=4)
    probe.prefill(trace[0].prompt, namespace=trace[0].namespace)
    store = MultimodalPrefixCache(model, max_bytes=probe.info().tensor_bytes, block_size=4)
    results = {r.name: store.prefill(r.prompt, namespace=r.namespace) for r in trace}
    assert results["repeat"].usage.computed_tokens == 0
    assert store.info().evictions > 0
    assert results["revisit"].usage.computed_tokens > 0
    torch.testing.assert_close(results["first"].logits, results["revisit"].logits)


@pytest.mark.parametrize("value", [True, 15, 16.0, 2**63])
def test_rejects_invalid_context(value):
    with pytest.raises(ValueError, match="context_tokens"):
        build_hybrid_workload(_fixture(Qwen3_5Config()), context_tokens=value)


@pytest.mark.parametrize("value", [True, 35.0, -(2**63) - 1, 2**64])
def test_rejects_invalid_seed(value):
    with pytest.raises(ValueError, match="seed"):
        build_hybrid_workload(_fixture(Qwen3_5Config()), seed=value)


def test_rejects_insufficient_text_ids():
    cfg = Qwen3_5Config()
    text = replace(cfg.text_config, vocab_size=13)
    cfg = replace(cfg, text_config=text, image_token_id=0, video_token_id=1,
                  vision_start_token_id=2, vision_end_token_id=3)
    with pytest.raises(ValueError, match="text IDs"):
        build_hybrid_workload(_fixture(cfg))
