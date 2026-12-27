"""Resident multimodal prefixes shared by independent request streams.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://llava-vl.github.io/blog/2024-01-30-llava-next/
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
https://arxiv.org/abs/2503.19786
"""

from contextlib import contextmanager, nullcontext
from functools import partial

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, LlavaNextProcessor,
    Qwen3VLProcessor, Qwen3_5Processor,
)
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_vl import Video


pytestmark = pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))


def _model(family, device):
    torch.manual_seed(352)
    return AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval().to(device)


def _compare(logits, state, reference):
    expected, fresh = reference
    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=4e-5)
    assert state.kv.owner == fresh.kv.owner
    assert (state.length, state.kv.batch_size) == (fresh.length, fresh.kv.batch_size)
    torch.testing.assert_close(state.key_mask, fresh.key_mask)
    torch.testing.assert_close(state.next_position, fresh.next_position)
    # Single unpadded rows expose every stored column, including short local
    # windows, as well as the full convolution history and recurrent matrices.
    torch.testing.assert_close(state.kv.layers, fresh.kv.layers, atol=2e-5, rtol=4e-5)


@contextmanager
def _requests(store, device):
    """Prepare all prompts before entering. Only the cache orders resident reads."""
    streams = (None, None)
    if device == "cuda":
        setup = torch.cuda.current_stream()
        streams = (torch.cuda.Stream(), torch.cuda.Stream())
        for stream in streams:
            stream.wait_stream(setup)

    issued = []

    def prefill(stream, prompt, namespace="main"):
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            result = store.prefill(prompt, namespace=namespace)
        issued.append((prompt, result))
        return result

    try:
        yield partial(prefill, streams[0]), partial(prefill, streams[1])
    finally:
        # Join only after scheduling every request, including eviction and clear.
        for stream in streams:
            if stream is not None:
                stream.synchronize()

    model = store.model
    for prompt, result in issued:
        reference = model.prefill(**prompt)
        _compare(result.logits, result.cache, reference)
        if result.usage.computed_tokens == 0:
            suffix = prompt["input_ids"].new_tensor([[7, 9]])
            _compare(*model.decode(suffix, result.cache), model.decode(suffix, reference[1]))


def test_qwen3_5_adaptive_recurrent_branch_and_namespace_clear(device):
    model = _model("qwen3_5", device)
    pack = Qwen3_5Processor(model.config)
    image = torch.randn(3, 16, 24)
    original, fork, third = [
        pack([[[1, 2], image, [4, 5, last]]], device=device) for last in (6, 7, 8)
    ]
    store = MultimodalPrefixCache(
        model, max_bytes=1 << 20, max_feature_bytes=1 << 16, block_size=4, hybrid_policy="adaptive",
    )

    with _requests(store, device) as (left, right):
        cold = left(original)
        promoted = right(fork)
        resumed = left(third)
        hit = right(third)
        private = left(third, namespace="other")
        store.clear(namespace="main")
        assert store.namespace_info("main").tensor_bytes == 0
        kept = right(third, namespace="other")
        rebuilt = left(third)

    for result in (cold, private, rebuilt):
        assert result.usage.matched_tokens == (0,) and result.usage.projected_misses == 1
    assert promoted.usage.matched_tokens == (0,) and promoted.usage.projected_hits == 1
    assert store.hybrid_info().promotions == 1
    assert resumed.usage.matched_images == (1,) and resumed.usage.computed_tokens == 3
    assert hit.usage.computed_tokens == kept.usage.computed_tokens == 0
    assert any(layer.keys() == {"memory", "conv"} for layer in hit.cache.kv.layers)


def test_llava_next_tile_reuse_and_replacement(device):
    model = _model("llava_next", device)
    cfg = model.config
    pack = LlavaNextProcessor(cfg)
    image = torch.randn(3, 32, 32)
    edited = image.clone()
    edited[:, 1:5, 2:6].neg_()  # Changes the overview and one of four detail tiles.
    original = pack([[[1, 2], image, [3]]], device=device)
    changed = pack([[[1, 2], edited, [3]]], device=device)
    reworded = pack([[[4], edited, [5]]], device=device)
    tile_bytes = cfg.image_seq_length * cfg.text_config.hidden_size * model.embedding.weight.element_size()
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_tile_bytes=5 * tile_bytes)

    with _requests(store, device) as (left, right):
        cold = left(original).usage
        partial_edit = right(changed).usage
        # A new header forces assembly from tiles written by both streams.
        repacked = left(reworded).usage
        hit = right(reworded).usage
        store.clear()
        rebuilt = left(reworded).usage

    assert cold.tile_misses == rebuilt.tile_misses == 5
    assert partial_edit.matched_tokens == (2,) and partial_edit.matched_images == (0,)
    assert (partial_edit.tile_hits, partial_edit.tile_misses) == (3, 2)
    assert repacked.matched_tokens == (0,) and (repacked.tile_hits, repacked.tile_misses) == (5, 0)
    assert hit.computed_tokens == hit.tile_hits == hit.tile_misses == 0
    assert store.tile_info().evictions == 2


def test_qwen3_vl_video_groups_after_span_eviction(device):
    model = _model("qwen3_vl", device)
    pack = Qwen3VLProcessor(model.config)
    frames = torch.randn(5, 3, 8, 16)
    original, relabelled = [
        pack([[[1], Video(frames, [[10], [stamp], [12]]), [7]]], device=device) for stamp in (11, 13)
    ]
    # Fit exactly one path. Replacing the second timestamp trims the resident
    # span to the first group without invalidating any visual projections.
    rows, _ = model.plan_prefix(original, 4, video_groups=True)
    logits, state = model.prefill(**original)
    boundary_bytes = model.config.text_config.hidden_size * logits.element_size()
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=state.kv.nbytes + len(rows[0].blocks) * boundary_bytes,
        max_feature_bytes=1 << 16, video_granularity="group", coalesce_kv=True,
    )

    with _requests(store, device) as (left, right):
        cold = left(original).usage
        changed = right(relabelled).usage
        hit = left(relabelled).usage
        restored = right(original).usage

    assert cold.projected_misses == 3 and store.info().evictions > 0
    for branch in (changed, restored):
        assert branch.matched_video_groups == (1,) and branch.matched_videos == (0,)
        assert (branch.projected_hits, branch.projected_misses) == (2, 0)
    assert hit.computed_tokens == 0 and hit.matched_video_groups == (3,) and hit.matched_videos == (1,)


def test_gemma3_sliding_and_global_history(device):
    model = _model("gemma3", device)
    pack = Gemma3Processor(model.config)
    window = model.config.text_config.sliding_window
    image = torch.randn(3, 16, 16)
    original, fork = [
        pack([[[2], image, [5] * window + [last]]], device=device) for last in (6, 7)
    ]
    store = MultimodalPrefixCache(model, block_size=4, max_bytes=1 << 20)

    with _requests(store, device) as (left, right):
        left(original)
        branch = right(fork).usage
        hit = left(fork)

    assert branch.matched_images == (1,) and 0 < branch.computed_tokens <= 4
    assert hit.usage.computed_tokens == 0
    assert {layer["key"].size(2) for layer in hit.cache.kv.layers} == {window - 1, hit.cache.length}
