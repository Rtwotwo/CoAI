"""Image/video interleaving, cross-request projection isolation and grouped CLIP work.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextVideoProcessor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.llava.vision import SpatialPatchProjection


@pytest.mark.parametrize("channels,patch,bias", [(3, 4, False), (5, 2, True), (2, 3, True)])
def test_nonoverlapping_patch_forward_and_backward(channels, patch, bias):
    """Check incomplete edges, storage order and the gradient of every parameter."""
    layer = SpatialPatchProjection(channels, 7, patch, bias=bias).double()
    pixels = torch.randn(4, channels, 13, 17, dtype=torch.double).transpose(-1, -2).requires_grad_()
    actual = layer._project_cells(pixels)
    reference = torch.nn.functional.conv2d(pixels, layer.weight, layer.bias, stride=patch)
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    upstream = torch.randn_like(reference)
    variables = (pixels, *layer.parameters())
    observed = torch.autograd.grad(actual, variables, upstream)
    expected = torch.autograd.grad(reference, variables, upstream)
    torch.testing.assert_close(observed, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision dispatch")
def test_frame_count_does_not_choose_a_reduced_precision_convolution():
    """Compare the real miss batch with an FP64 reference, retaining process settings."""
    torch.manual_seed(142)
    layer = SpatialPatchProjection(3, 32, 4, bias=False).cuda()
    pixels = torch.randn(10, 3, 16, 16, device="cuda")
    expected = torch.nn.functional.conv2d(pixels.double(), layer.weight.double(), stride=4).float()
    before = torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()
    for size in (1, 4, 10):
        torch.testing.assert_close(layer(pixels[:size]), expected[:size], atol=1e-5, rtol=3e-5)
    assert (torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()) == before


def build(*, mode="group", pool="average", device="cpu", feature_bytes=1 << 20):
    torch.manual_seed(40)
    config = replace(AutoConfig.for_model("llava_next_video"), spatial_pool_mode=pool)
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    cache = MultimodalPrefixCache(
        model, max_bytes=1 << 24, max_feature_bytes=feature_bytes, block_size=4,
        coalesce_kv=True, video_granularity=mode,
    )
    return LlavaNextVideoProcessor(config), cache


def checked(cache, prompt, namespace="user"):
    model = cache.model
    work = []
    with model.vision_tower.register_forward_pre_hook(lambda _, args: work.append(len(args[0]))):
        actual = cache.prefill(prompt, namespace=namespace)
    logits, reference = model.prefill(**prompt)
    state = actual.cache
    torch.testing.assert_close(actual.logits, logits, atol=1e-5, rtol=3e-5)
    continuation = prompt["input_ids"].new_tensor([[5, 8]]).expand(len(logits), -1)
    decoded, state = model.decode(continuation, state)
    target, reference = model.decode(continuation, reference)
    torch.testing.assert_close(decoded, target, atol=1e-5, rtol=3e-5)
    assert torch.equal(state.key_mask, reference.key_mask)
    assert torch.equal(state.next_position, reference.next_position)
    for observed, expected in zip(state.kv.layers, reference.kv.layers, strict=True):
        for field in ("key", "value"):
            torch.testing.assert_close(
                observed[field].transpose(1, 2)[state.key_mask],
                expected[field].transpose(1, 2)[reference.key_mask],
                atol=1e-5, rtol=3e-5,
            )
    return actual.usage, work


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("pool", ["average", "max", "conv"])
def test_interleaved_adjacent_variable_clips_and_temporal_padding(pool, device):
    process, cache = build(pool=pool, device=device)
    image = torch.randn(3, 16, 24)
    clip = torch.randn(4, 3, 16, 16)
    small = clip[:2]
    rows = [[[1], image, [2], small, clip, [3]], [[4], clip.flip(0), image], [[6]]]
    prompt = process(rows, device=device, padding_side="right")
    cold, work = checked(cache, prompt)
    assert cold.projected_misses == 5
    assert cold.coalesced_images == 2
    assert sum(work) == prompt["pixel_values"].size(1) + 4
    assert prompt["video_frame_counts"].tolist() == [2, 4, 4]
    prompt["pixel_values_videos"][0, 2:].fill_(123.)
    warm, work = checked(cache, prompt)
    assert work == [] and warm.computed_tokens == 0
    assert warm.matched_videos == (2, 1, 0) and warm.matched_video_groups == (6, 4, 0)
    malformed = dict(prompt, video_frame_counts=prompt["input_ids"].new_tensor([3, 4, 4]))
    with pytest.raises(ValueError):
        cache.prefill(malformed, namespace="user")
    with pytest.raises(ValueError):
        cache.prefill(dict(prompt, video_hidden_states=torch.zeros(1)), namespace="user")


@pytest.mark.parametrize("mode", ["clip", "group"])
@pytest.mark.parametrize("feature_bytes", [0, 1, 1 << 20])
def test_partial_or_whole_edit_across_stores(mode, feature_bytes):
    process, cache = build(mode=mode, feature_bytes=feature_bytes)
    x = torch.randn(4, 3, 16, 16)
    y = x.clone()
    y[-1].neg_()
    first = process([[[1], x, [5]]])
    changed = process([[[1], y, [5]]])
    checked(cache, first)
    edited, work = checked(cache, changed)
    assert work == ([1] if mode == "group" else [4])
    assert edited.matched_tokens == (1 + (3 * process.config.video_tokens_per_frame if mode == "group" else 0),)
    assert edited.matched_videos == (0,)
    shifted, work = checked(cache, process([[[2], y, [5]]]))
    assert shifted.matched_tokens == (0,)
    assert work == ([] if feature_bytes > 1 else [4])
    assert cache.feature_info().tensor_bytes <= feature_bytes
    _, work = checked(cache, changed, "other")
    assert work == [4]
    with torch.no_grad():
        next(cache.model.multi_modal_projector.parameters()).add_(0.01)
    fresh, work = checked(cache, changed)
    assert fresh.matched_tokens == (0,) and work == [4]
    assert cache.info().invalidations == 1
