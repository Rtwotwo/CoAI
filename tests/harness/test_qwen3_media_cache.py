"""Qwen3-VL image and video projection reuse across causal prompt changes.

DeepStack and time alignment https://arxiv.org/abs/2511.21631
"""

from dataclasses import replace

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_vl import (
    Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Video,
)


def build(*, taps=(0, 1), budget=1 << 20, kv=1 << 20):
    torch.manual_seed(372)
    cfg = Qwen3VLConfig(vision_config={"deepstack_visual_indexes": taps}, text_config={"num_hidden_layers": 4})
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    cache = MultimodalPrefixCache(model, max_bytes=kv, max_feature_bytes=budget, block_size=4)
    return model, Qwen3VLProcessor(cfg), cache


def check_snapshot(actual, expected):
    assert torch.equal(actual.key_mask, expected.key_mask)
    assert torch.equal(actual.next_position, expected.next_position)
    for left, right in zip(actual.kv.layers, expected.kv.layers, strict=True):
        for key in ("key", "value"):
            torch.testing.assert_close(
                left[key].transpose(1, 2)[actual.key_mask], right[key].transpose(1, 2)[expected.key_mask],
                atol=5e-6, rtol=3e-5,
            )


def check(cache, prompt, *, namespace="one", calls=None):
    """Count only the cache's tower work and compare with an independent raw run."""
    model = cache.model

    def record(module, args):
        calls.append(args[1].tolist())

    if calls is None:
        calls = []
    with model.model.visual.register_forward_pre_hook(record):
        result = cache.prefill(prompt, namespace=namespace)
    logits, raw = model.prefill(**prompt)
    torch.testing.assert_close(result.logits, logits, atol=5e-6, rtol=3e-5)
    check_snapshot(result.cache, raw)
    tokens = torch.tensor([[3, 8]]).expand(len(logits), -1)
    decoded, actual = model.decode(tokens, result.cache)
    expected, fresh = model.decode(tokens, raw)
    torch.testing.assert_close(decoded, expected, atol=5e-6, rtol=3e-5)
    check_snapshot(actual, fresh)
    return result.usage


@pytest.mark.parametrize("taps", [(), (0, 2), (0, 1, 2)])
def test_mixed_padded_rows_duplicates_and_reordered_media(taps):
    model, proc, cache = build(taps=taps)
    a, b = torch.randn(3, 16, 24), torch.randn(3, 8, 8)
    clip = Video(torch.randn(3, 3, 16, 16), [[10], [11, 12]])
    short = Video(torch.randn(5, 3, 8, 16), [[13], [], [14]])
    relabelled = replace(clip, timestamps=[[20, 21], [22]])
    batch = proc([
        [[1], a, clip, b, [7], short, a, relabelled, [9]],
        [[2], relabelled, b, [3]],
        [[4, 5]],
    ])
    # Give the second row padding on both sides and leave the text row left-padded.
    for key in ("input_ids", "attention_mask"):
        batch[key][1] = batch[key][1].roll(1)
    calls = []
    cold = check(cache, batch, calls=calls)
    assert calls == [[[1, 4, 6], [1, 2, 2]], [[2, 4, 4], [3, 2, 4]]]
    assert (cold.projected_misses, cold.coalesced_images, cold.projected_hits) == (4, 2, 2)
    info = cache.feature_info()
    assert info.images == 4
    assert info.tensor_bytes == (6 + 1 + 8 + 6) * (1 + len(taps)) * model.config.text_config.hidden_size * 4

    calls.clear()
    warm = check(cache, batch, calls=calls)
    assert warm.computed_tokens == warm.projected_hits == warm.projected_misses == 0
    assert warm.matched_images == warm.matched_videos == (3, 1, 0)
    other = proc([[[6, 7], short, b, relabelled, [1], a, clip]])
    reused = check(cache, other, calls=calls)
    assert reused.matched_tokens == (0,) and reused.projected_hits == 5
    assert not calls

    # A new item between resident entries must stay in its original slot.
    mixed = proc([[[8], b, clip, -a, replace(short, frames=-short.frames), a, short]])
    update = check(cache, mixed, calls=calls)
    assert (update.projected_hits, update.projected_misses) == (4, 2)
    assert calls == [[[1, 4, 6]], [[3, 2, 4]]]


def test_time_labels_change_kv_but_only_pixel_edits_recompute_video():
    _, proc, cache = build()
    image = torch.randn(3, 16, 24)
    clip = Video(torch.randn(3, 3, 16, 16), [[5], [6, 7]])
    tail = torch.randn(3, 8, 8)
    calls = []

    def run(video, last=9):
        return check(cache, proc([[[1], image, video, tail, [last]]]), calls=calls)

    assert run(clip).projected_misses == 3
    calls.clear()
    changed = replace(clip, timestamps=[[5], [6, 8, 10]])
    for item in (changed, replace(clip, timestamps=[[4, 3], [6, 7]])):
        usage = run(item)
        assert usage.matched_images == (1,) and usage.matched_videos == (0,)
        assert usage.projected_hits == 2 and usage.projected_misses == 0
    # Reuse the recomputed cursor after a longer timestamp and rectangular image.
    suffix = run(changed, last=11)
    assert suffix.matched_videos == (1,) and suffix.matched_images == (2,)
    assert suffix.computed_tokens == 1 and suffix.projected_hits == 0
    assert not calls
    edited = clip.frames.clone()
    edited[-1, 0, 0, 0] += 1
    update = run(replace(clip, frames=edited))
    assert update.matched_videos == (0,) and update.projected_misses == update.projected_hits == 1
    assert calls == [[[2, 4, 4]]]


def test_equal_patches_still_distinguish_modality_layout_dtype_and_revision():
    model, proc, cache = build()
    image = torch.zeros(3, 8, 16)
    clip = Video(image[None])
    prompt = proc([[[1], image, clip]])
    assert torch.equal(prompt["pixel_values"], prompt["pixel_values_videos"])
    assert check(cache, prompt).projected_misses == 2
    rotated = proc([[[1], image.transpose(1, 2), clip]])
    usage = check(cache, rotated)
    assert usage.matched_images == (0,) and usage.projected_misses == usage.projected_hits == 1
    converted = dict(prompt, pixel_values_videos=prompt["pixel_values_videos"].double())
    assert check(cache, converted).projected_misses == 1
    assert check(cache, prompt, namespace="two").projected_misses == 2
    cache.clear(namespace="two")
    assert check(cache, prompt).computed_tokens == 0
    with torch.no_grad():
        model.model.visual.deepstack_merger_list[-1].linear_fc2.bias.add_(0.5)
    updated = check(cache, prompt)
    assert updated.matched_tokens == (0,) and updated.projected_misses == 2
    assert cache.info().invalidations == 1 and cache.feature_info().images == 2


def test_budget_includes_all_levels_and_keeps_whole_videos():
    # One merged token with two residuals and a 64-wide FP32 embedding.
    unit = 3 * 64 * 4
    _, proc, cache = build(budget=unit, kv=1)
    a, b = torch.randn(3, 8, 8), torch.randn(3, 8, 8)
    clip = Video(torch.randn(3, 3, 8, 8))
    usage = check(cache, proc([[a, b, a, clip, clip]]))
    assert usage.projected_misses == 3 and usage.coalesced_images == 2
    info = cache.feature_info()
    assert info.evictions == info.bypasses == info.images == 1 and info.tensor_bytes == unit
    again = check(cache, proc([[clip, b]]))
    assert again.projected_hits == again.projected_misses == 1
    assert cache.feature_info().bypasses == 2 and cache.info().blocks == 0
    cache.clear()
    assert cache.feature_info().tensor_bytes == 0


def test_malformed_requests_fail_before_lookup_even_when_warm():
    model, proc, cache = build()
    prompt = proc([[[1], torch.randn(3, 8, 8), Video(torch.randn(3, 3, 8, 8), [[4], [5]])]])
    check(cache, prompt)
    before = cache.feature_info()
    broken = prompt["input_ids"].clone()
    broken[0, -2] = model.config.image_token_id
    for change in (
        dict(input_ids=broken),
        dict(pixel_values=None),
        dict(video_grid_thw=torch.tensor([[1, 2, 2], [1, 1, 4]])),
        dict(pixel_values_videos=prompt["pixel_values_videos"][:-1]),
        dict(pixel_values=prompt["pixel_values"].long()),
        dict(image_features=prompt["pixel_values"]),
    ):
        with pytest.raises(ValueError):
            cache.prefill({**prompt, **change}, namespace="one")
    assert cache.feature_info() == before
    assert check(cache, prompt).computed_tokens == 0
