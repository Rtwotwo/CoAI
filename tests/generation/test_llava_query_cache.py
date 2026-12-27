"""Check tiled LLaVA-NeXT prefix replay against uncached, untiled SDPA.

https://docs.vllm.ai/en/latest/design/prefix_caching/
See docs/prefill.md for dense batching and docs/llava_next_video.md for frame reuse.
"""

from dataclasses import replace

import torch

from coai import (
    AutoModelForImageTextToText, LlavaNextConfig, LlavaNextProcessor,
    LlavaNextVideoConfig, LlavaNextVideoProcessor,
)
from coai.generation import MultimodalPrefixCache


def _models(config, **options):
    reference = AutoModelForImageTextToText.from_config(config).eval()
    tiled = AutoModelForImageTextToText.from_config(replace(config, text_query_chunk_size=3)).eval()
    tiled.load_state_dict(reference.state_dict())
    store = MultimodalPrefixCache(tiled, max_bytes=1 << 20, block_size=4, coalesce_kv=True, **options)
    return store, reference


def _check_cache(actual, expected, visible):
    assert torch.equal(actual.key_mask, visible)
    assert torch.equal(actual.next_position, visible.sum(1))
    assert actual.length == expected.length == visible.size(1)
    # Restored padding may be zero-filled even when a dense forward wrote KV there.
    for layer, target in zip(actual.kv.layers, expected.kv.layers, strict=True):
        for field in ("key", "value"):
            torch.testing.assert_close(
                layer[field].transpose(1, 2)[visible], target[field].transpose(1, 2)[visible],
                atol=1e-5, rtol=3e-5,
            )


def _check_continuation(store, reference, prompt, result):
    logits, fresh = reference.prefill(**prompt)
    torch.testing.assert_close(result.logits, logits, atol=1e-5, rtol=3e-5)
    visible = prompt["attention_mask"]
    _check_cache(result.cache, fresh, visible)

    # Five new tokens cross a query tile boundary in every row.
    suffix = torch.arange(20, 20 + 5 * len(logits)).reshape(len(logits), 5)
    decoded, continued = store.model.decode(suffix, result.cache)
    target, fresh = reference.decode(suffix, fresh)
    torch.testing.assert_close(decoded, target, atol=1e-5, rtol=3e-5)
    _check_cache(continued, fresh, torch.cat((visible, torch.ones_like(suffix, dtype=torch.bool)), dim=1))


def test_llava_next_dense_prefix_forks_on_image_and_text_edits():
    """Restore a short row and replay two different suffixes from one coalesced history."""
    torch.manual_seed(71)
    config = LlavaNextConfig(attention_backend="sdpa")
    process = LlavaNextProcessor(config)
    store, reference = _models(config)
    prefix = [[1, 2, 3], torch.randn(3, 12, 28), [4, 5]]
    image = torch.randn(3, 28, 12)
    tail = [6, 7, 8, 9, 10, 11, 12, 13, 14]
    original = process([[*prefix, image, tail], prefix], padding_side="right")
    cold = store.prefill(original, namespace="images", batch_dense=True)
    assert cold.strategy == "cold_batch"
    assert cold.usage.matched_tokens == (0, 0)

    edited = tail.copy()
    edited[6] = 42
    prompt = process([prefix, [*prefix, -image, tail], [*prefix, image, edited]], padding_side="right")
    result = store.prefill(prompt, namespace="images", batch_dense=True)
    short, full, _ = prompt["attention_mask"].sum(1).tolist()
    # The text edit invalidates the second four-token block and its trailing token.
    assert result.strategy == "mixed_batch"
    assert result.usage.matched_images == (1, 1, 2)
    assert result.usage.matched_tokens == (short, short, full - 5)
    assert result.usage.computed_tokens == full - short + 5
    _check_continuation(store, reference, prompt, result)

    hit = store.prefill(prompt, namespace="images", batch_dense=True)
    assert hit.strategy == "resident_batch"
    assert hit.usage.matched_tokens == (short, full, full)
    assert hit.usage.computed_tokens == 0
    torch.testing.assert_close(hit.logits, result.logits)
    _check_cache(hit.cache, result.cache, prompt["attention_mask"])


def test_llava_next_video_ragged_replay_after_middle_frame_edit():
    """Reuse the still and leading frames while rebuilding causal KV through the unchanged last frame."""
    torch.manual_seed(72)
    config = LlavaNextVideoConfig(attention_backend="sdpa")
    process = LlavaNextVideoProcessor(config)
    store, reference = _models(config, max_feature_bytes=1 << 18, video_granularity="group")
    prefix = [[1], torch.randn(3, 16, 24), [2]]
    clip = torch.randn(5, 3, 16, 16)
    short = [[7], torch.randn(2, 3, 16, 16), [8]]
    tail = [3, 4]
    original = process([[*prefix, clip, tail], short], padding_side="left")
    store.prefill(original, namespace="clips")

    edited = clip.clone()
    edited[2:4] = -clip[2]
    prompt = process([short, [*prefix, edited, tail]], padding_side="left")
    result = store.prefill(prompt, namespace="clips")
    small, large = prompt["attention_mask"].sum(1).tolist()
    replay = 3 * config.video_tokens_per_frame + len(tail)
    usage = result.usage
    assert usage.matched_images == (0, 1)
    assert usage.matched_videos == (1, 0)
    assert usage.matched_video_groups == (2, 2)
    assert usage.matched_tokens == (small, large - replay)
    assert usage.computed_tokens == replay
    # The repeated replacement shares one projection. The last frame already has one.
    assert (usage.projected_misses, usage.coalesced_images, usage.projected_hits) == (1, 1, 1)
    _check_continuation(store, reference, prompt, result)
