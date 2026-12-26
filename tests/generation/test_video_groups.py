"""Temporal projection reuse must preserve each row's causal and rotary history.

Reference layout
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor, Qwen3_5Processor, Qwen3_5MoeProcessor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_vl import Video


FAMILIES = {
    "qwen3_vl": Qwen3VLProcessor,
    "qwen3_5": Qwen3_5Processor,
    "qwen3_5_moe": Qwen3_5MoeProcessor,
}
DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def setup_cache(family="qwen3_vl", device="cpu", **options):
    torch.manual_seed(142)
    cfg = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    options.setdefault("max_feature_bytes", 1 << 20)
    cache = MultimodalPrefixCache(
        model, block_size=3, max_bytes=1 << 22, video_granularity="group", **options,
    )
    return FAMILIES[family](cfg), cache


def check(store, prompt, namespace="A"):
    result = store.prefill(prompt, namespace=namespace)
    logits, state = store.model.prefill(**prompt)
    actual, cache = result.logits, result.cache
    for step in range(2):
        torch.testing.assert_close(actual, logits, atol=1e-5, rtol=3e-5)
        assert torch.equal(cache.key_mask, state.key_mask)
        assert torch.equal(cache.next_position, state.next_position)
        for left, right in zip(cache.kv.layers, state.kv.layers, strict=True):
            assert left.keys() == right.keys()
            for name, value in left.items():
                expected = right[name]
                if name in ("key", "value"):
                    value = value.transpose(1, 2)[cache.key_mask]
                    expected = expected.transpose(1, 2)[state.key_mask]
                torch.testing.assert_close(value, expected, atol=1e-5, rtol=3e-5)
        if not step:
            tokens = prompt["input_ids"].new_tensor([[3, 8]]).expand(len(logits), -1)
            actual, cache = store.model.decode(tokens, cache)
            logits, state = store.model.decode(tokens, state)
    return result.usage


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", FAMILIES)
def test_relabel_edit_restore_and_cross_clip_prefix(device, family):
    processor, cache = setup_cache(family, device)
    frames = torch.randn(5, 3, 16, 24)

    def make(source=frames, stamps=((10,), (11,), (12,))):
        return processor([[[1, 2], Video(source, stamps), [7]]], device=device)

    cold = check(cache, make())
    assert cold.projected_misses == 3
    changed = check(cache, make(stamps=[[10], [8, 9], [12]]))
    assert changed.matched_video_groups == (1,) and changed.matched_videos == (0,)
    assert changed.projected_hits == 2 and changed.projected_misses == 0
    edited = frames.clone()
    edited[-1].neg_()
    late = check(cache, make(edited))
    assert late.matched_video_groups == (2,)
    assert late.projected_hits == 0 and late.projected_misses == 1
    restored = check(cache, make())
    assert restored.computed_tokens == 0 and restored.matched_videos == (1,)
    assert restored.matched_video_groups == (3,)
    # A shorter request ends at a previously internal boundary.
    trimmed = check(cache, make(frames[:4], [[10], [11]]))
    assert trimmed.matched_video_groups == (2,) and trimmed.matched_videos == (1,)
    # Replacing the last duplicated temporal pad changes the projection.
    extended = check(cache, make(torch.cat([frames, -frames[-1:]])))
    assert extended.matched_video_groups == (2,) and extended.projected_misses == 1
    assert check(cache, make(), "B").projected_misses == 3


@pytest.mark.parametrize("family", FAMILIES)
def test_same_pixels_different_layout_and_row_multiplicity(family):
    processor, cache = setup_cache(family)
    image = torch.randn(3, 16, 24)
    pair = image.expand(2, -1, -1, -1)
    clip = Video(torch.cat((pair, pair)), [[], [8]])
    mixed = processor([[[1], image, clip, Video(pair), [3]], [[2], clip, [4]], [[5]]])
    cold = check(cache, mixed)
    assert cold.projected_misses == 2  # Separate entries for image and temporal convolution.
    assert cold.projected_hits + cold.coalesced_images == 4
    warm = check(cache, mixed)
    assert warm.matched_video_groups == (3, 2, 0)
    assert warm.matched_videos == (2, 1, 0)
    assert warm.matched_images == (1, 0, 0)
    # Reinterpret identical packed bytes with a transposed patch lattice.
    changed = dict(mixed, video_grid_thw=mixed["video_grid_thw"][:, [0, 2, 1]])
    moved = check(cache, changed)
    assert moved.projected_misses == 1 and moved.matched_video_groups == (0, 0, 0)
    bad = dict(mixed, video_grid_thw=mixed["video_grid_thw"].clone())
    bad["video_grid_thw"][0, 0] += 1
    with pytest.raises(ValueError):
        cache.prefill(bad, namespace="A")


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("policy", ["media", "adaptive", "all", "terminal"])
def test_sparse_hybrid_checkpoints_with_bounded_raw_suffix(family, policy):
    processor, cache = setup_cache(
        family, max_prefill_tokens=4, hybrid_policy=policy, max_feature_bytes=0,
    )
    frames = torch.randn(6, 3, 16, 24)

    def ask(token):
        return processor([[[1], Video(frames, [[2], [3], [token]]), [8]]], return_mm_token_type_ids=True)

    warm = ask(4)
    check(cache, warm)
    branch = check(cache, ask(5))
    assert branch.matched_video_groups == ((2,) if policy in ("media", "all") else (0,))
    third = check(cache, ask(6))
    assert third.matched_video_groups == ((0,) if policy == "terminal" else (2,))
    assert check(cache, warm).computed_tokens == 0
    warm["mm_token_type_ids"].zero_()
    with pytest.raises(ValueError):
        cache.prefill(warm, namespace="A")


@pytest.mark.parametrize("packed", [True, False])
def test_kv_only_and_whole_clip_compatibility(packed):
    processor, cache = setup_cache(max_feature_bytes=0, packed_kv=packed, coalesce_kv=packed)
    frames = torch.randn(6, 3, 16, 24)
    original = processor([[[1], Video(frames), [2]]])
    swapped = processor([[[1], Video(frames[[0, 1, 4, 5, 2, 3]]), [2]]])
    check(cache, original)
    assert check(cache, swapped).matched_video_groups == (1,)
    old = MultimodalPrefixCache(cache.model, max_bytes=1 << 20)
    assert check(old, original).matched_video_groups == ()
    assert check(old, swapped).matched_tokens == (1,)
    with pytest.raises(ValueError, match="video_granularity"):
        MultimodalPrefixCache(cache.model, max_bytes=100, video_granularity="frame")
    with pytest.raises(TypeError, match="temporal groups"):
        MultimodalPrefixCache(object(), max_bytes=100, video_granularity="group")
