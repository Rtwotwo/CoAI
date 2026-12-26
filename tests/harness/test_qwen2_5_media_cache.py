"""Temporal-group and contextual reuse in Qwen2.5-VL.

https://arxiv.org/abs/2502.13923
Use the actual vision input grids as the work oracle. The numerical
reference recomputes every grid, text position and language layer.
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen2_5_VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.harness.prefix_benchmark import benchmark_prefix
from coai.models.vision_language.qwen2_5_vl import Video


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(device="cpu", *, window=None, packed=True, budget=1 << 20, tree=1 << 20):
    torch.manual_seed(4028)
    config = AutoConfig.for_model("qwen2_5_vl")
    if window is not None:
        text = replace(config.text_config, sliding_window=window, use_sliding_window=True,
                       layer_types=("sliding_attention", "full_attention"))
        config = replace(config, text_config=text)
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    store = MultimodalPrefixCache(model, max_bytes=tree, block_size=3,
                                  max_feature_bytes=budget, packed_kv=packed)
    return store, Qwen2_5_VLProcessor(config)


def assert_close(a, b):
    torch.testing.assert_close(a, b, atol=1e-5, rtol=3e-5)


@torch.no_grad()
def check(store, prompt, namespace="one", *, calls=None):
    """Compare returned caches, scores and positions including the next three tokens."""
    model = store.model

    def record(_module, args):
        if calls is not None:
            calls.extend(map(tuple, args[1].tolist()))

    with model.model.visual.register_forward_pre_hook(record):
        state = store.prefill(prompt, namespace=namespace)
    logits, full = model.prefill(**prompt)
    assert_close(state.logits, logits)
    assert torch.equal(state.cache.key_mask, full.key_mask)
    assert torch.equal(state.cache.next_position, full.next_position)
    for got, expected in zip(state.cache.kv.layers, full.kv.layers, strict=True):
        for name in ("key", "value"):
            offset = full.length - expected[name].size(2)
            active = full.key_mask[:, offset:]
            assert got[name].shape == expected[name].shape
            assert_close(got[name].transpose(1, 2)[active], expected[name].transpose(1, 2)[active])
    follow = torch.tensor([[4, 7, 6]], device=logits.device).expand(len(logits), -1)
    assert_close(model.decode(follow, state.cache)[0], model.decode(follow, full)[0])
    return state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("packed", [True, False])
def test_edit_and_retime_mixed_media(device, packed):
    store, pack = build(device, packed=packed)
    image = torch.randn(3, 24, 16, device=device)
    clip = torch.randn(5, 3, 16, 24, device=device)
    other = torch.randn(3, 3, 8, 16, device=device)
    calls = []

    def run(frames=clip, interval=1., header=8, question=11, namespace="one"):
        calls.clear()
        rows = [[[header, 2], image, [4, 1], Video(frames, interval), [4], Video(other, 2.), [question]],
                [[1, 3, 5]], [[4], image, [5]]]
        return check(store, pack(rows, device=device), namespace, calls=calls)

    cold = run()
    assert cold.usage.projected_misses == 6 and cold.usage.projected_hits == 1
    assert calls == [(1, 6, 4)] + [(1, 4, 6)] * 3 + [(1, 2, 4)] * 2
    exact = run()
    assert not calls and exact.usage.computed_tokens == 0
    assert exact.usage.matched_videos == (2, 0, 0)
    assert run(question=12).usage.computed_tokens == 1 and not calls
    changed = run(interval=3.)
    assert not calls and changed.usage.matched_images[0] == 1
    assert changed.usage.matched_videos[0] == 0 and changed.usage.projected_hits == 5
    assert changed.cache.next_position[0] - cold.cache.next_position[0] == 16
    assert not torch.allclose(changed.logits[0], cold.logits[0])
    edited = clip.clone()
    edited[2].neg_()
    new = run(edited)
    assert calls == [(1, 4, 6)]
    assert new.usage.projected_hits == 4 and new.usage.projected_misses == 1
    assert new.usage.matched_tokens[0] == 12
    assert run(header=9).usage.projected_hits == 6 and not calls
    assert run(namespace="two").usage.projected_misses == 6
    # Exact hit snapshots must not expose the persistent tree's backing storage.
    exact.cache.kv.layers[0]["key"].zero_()
    assert run().usage.computed_tokens == 0 and not calls


@pytest.mark.parametrize("budget", [0, 1, 1 << 20])
def test_two_clips_remaining_intervals_and_duplicate_groups(budget):
    store, pack = build(budget=budget)
    pair = torch.randn(2, 3, 16, 24)
    clip = torch.cat((pair, pair, pair))
    a = Video(clip, 3.)
    b = Video(clip, 0.5)
    first = pack([[[1], a, [7], b, [1, 2]]])
    observed = check(store, first)
    if budget:
        assert observed.usage.projected_misses == 1 and observed.usage.coalesced_images == 5
    second = pack([[[1], a, [8], Video(clip, 5.), [2]]])
    second["seconds_per_grid_ts"] = second.pop("second_per_grid_ts")
    state = check(store, second)
    assert state.usage.matched_videos == (1,)
    assert state.usage.matched_tokens == (21,)
    assert state.usage.projected_hits == (3 if budget > 1 else 0)
    assert store.feature_info().tensor_bytes <= budget
    if budget == 1:
        assert store.feature_info().bypasses == 2
    # Both spellings use the pinned upstream integer interval convention.
    alias = dict(second, seconds_per_grid_ts=[3.75, 5.25])
    assert check(store, alias).usage.computed_tokens == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window", [1, 2, 5, 64])
def test_tree_edges_and_resumable_branches_with_local_layers(device, window):
    store, pack = build(device, window=window)
    image = torch.randn(3, 16, 16, device=device)
    clip = Video(torch.randn(5, 3, 16, 24, device=device), 2.)
    first = pack([[[4], image, [9] * 21, clip, [8]], [[2, 4, 5]]], device=device)
    check(store, first)
    # Branch earlier than the final window of the original request.
    second = pack([[[4], image, [7, 1], clip, [8]], [[2, 4, 5]]], device=device)
    branch = check(store, second)
    assert branch.usage.matched_tokens == (7, 3)
    prefix = MultimodalHarness(store.model).prepare(second, prefix_cache=store, namespace="one")
    assert prefix.reuse.computed_tokens == 0
    assert prefix.cache.kv.layers[0]["key"].size(2) == min(window - 1, prefix.cache.length)
    ids = torch.tensor([[4, 5], [2, 3], [6, 7]], device=device)
    owners = [0, 1, 0]
    harness = MultimodalHarness(store.model)
    batch = harness.fork(prefix, ids, owners=owners, tile_size=3)
    selected = prefix.cache.select(ids.new_tensor(owners))
    reference, previous = store.model.decode(ids, selected)
    assert_close(batch.logits, reference[:, -1])
    for _ in range(3):
        batch = harness.advance(batch, ids, tile_size=3)
        reference, previous = store.model.decode(ids, previous)
        assert_close(batch.logits, reference[:, -1])
        assert torch.equal(batch.materialize(store.model, 1).next_position, previous.next_position[1:2])
    bad = dict(second, attention_mask=second["attention_mask"].clone())
    bad["attention_mask"][0, -1] = False
    with pytest.raises(ValueError, match="left padding"):
        store.prefill(bad, namespace="one")


def test_validate_even_on_hits_and_invalidate_after_training():
    store, pack = build()
    batch = pack([[[7], Video(torch.randn(3, 3, 16, 16), 2.), [6]]])
    check(store, batch)
    for changes in (dict(second_per_grid_ts=[float("inf")]), dict(second_per_grid_ts=[-1]),
                    dict(second_per_grid_ts=[]), dict(seconds_per_grid_ts=[1.]),
                    dict(pixel_values_videos=batch["pixel_values_videos"][:-1]),
                    dict(video_grid_thw=torch.tensor([[1, 4, 4]])),
                    dict(video_features=torch.ones(2, 64)), dict(labels=batch["input_ids"])):
        with pytest.raises(ValueError):
            store.prefill(dict(batch, **changes), namespace="one")
    with torch.no_grad():
        store.model.model.visual.merger.mlp[-1].bias.add_(0.001)
    result = check(store, batch)
    assert result.usage.projected_misses == 2 and result.usage.matched_tokens == (0,)
    assert store.info().invalidations == 1


def test_profile_replays_exact_edited_group():
    report = benchmark_prefix(family="qwen2_5_vl", text_length=12, image_size=16,
                              warmup=0, repeats=1, frames=5, profile=True)
    assert report["projected_units_per_item"] == 3
    edit = report["transitions"]["edited_frame"]
    assert edit["verification"]["usage"]["projected_misses"] == 1
    assert edit["verification"]["usage"]["projected_hits"] == 2
    assert edit["phases"]["vision"]["calls"] == 1
    assert "vision" not in report["transitions"]["different_timestamp"]["phases"]
