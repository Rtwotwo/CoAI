"""Cross-request hybrid prefix reuse with real Qwen3.5 state and media.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://arxiv.org/abs/2412.06464
"""

from dataclasses import replace

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_5_vl import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor, Video,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(device="cpu", *, kernel=4):
    torch.manual_seed(352)
    cfg = Qwen3_5Config()
    cfg = replace(cfg, text_config=replace(cfg.text_config, linear_conv_kernel_dim=kernel))
    return Qwen3_5ForConditionalGeneration(cfg).eval().to(device), Qwen3_5Processor(cfg)


def compare(logits, cache, reference):
    expected, fresh = reference
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=3e-5)
    assert cache.kv.owner == fresh.kv.owner
    assert cache.length == fresh.length and cache.kv.batch_size == fresh.kv.batch_size
    assert torch.equal(cache.key_mask, fresh.key_mask)
    assert torch.equal(cache.next_position, fresh.next_position)
    for actual, target in zip(cache.kv.layers, fresh.kv.layers, strict=True):
        assert actual.keys() == target.keys()
        for name, value in actual.items():
            other = target[name]
            if name in ("key", "value"):
                value = value.transpose(1, 2)[cache.key_mask]
                other = other.transpose(1, 2)[fresh.key_mask]
            torch.testing.assert_close(value, other, atol=1e-5, rtol=3e-5)


def checked(store, prompt, namespace="a"):
    result = store.prefill(prompt, namespace=namespace)
    compare(result.logits, result.cache, store.model.prefill(**prompt))
    return result


@pytest.mark.parametrize("device", DEVICES)
def test_replay_each_text_boundary_and_branch_once(monkeypatch, device):
    model, proc = build(device)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=3)
    ids = [3, 8, 5, 2, 7, 6, 11, 12]
    prompt = proc([[ids]], device=device)
    # Independent chunk sizes cross both stored boundaries.
    _, cache = model.prefill(prompt["input_ids"][:, :2])
    _, cache = model.decode(prompt["input_ids"][:, 2:7], cache)
    logits, cache = model.decode(prompt["input_ids"][:, 7:], cache)
    compare(logits[:, -1], cache, model.prefill(**prompt))

    calls = []
    append = model.prefill_suffix

    def record(inputs, previous):
        calls.append((previous.length if previous else 0, inputs["input_ids"][0].tolist()))
        return append(inputs, previous)

    monkeypatch.setattr(model, "prefill_suffix", record)
    cold = checked(store, prompt)
    assert calls == [(0, ids[:3]), (3, ids[3:6]), (6, ids[6:])]
    assert cold.usage.computed_tokens == len(ids)
    calls.clear()
    # A caller may mutate either a cold result or a materialized hit.
    for result in (cold, checked(store, prompt)):
        for layer in result.cache.kv.layers:
            for tensor in layer.values():
                tensor.zero_()
    for stop in (3, 6, 8):
        hit = checked(store, proc([[ids[:stop]]], device=device))
        assert hit.usage.computed_tokens == 0
    assert not calls
    branch = checked(store, proc([[ids[:3] + [9, 8, 7, 6]]], device=device))
    assert branch.usage.matched_tokens == (3,)
    assert calls == [(3, [9, 8, 7]), (6, [6])]
    assert checked(store, prompt).usage.computed_tokens == 0


@pytest.mark.parametrize("device", DEVICES)
def test_complete_media_boundaries_and_projection_hits(device):
    model, proc = build(device)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16, block_size=2)
    image = torch.randn(3, 16, 24)
    video = Video(torch.randn(3, 3, 8, 16), [[7], [8, 9]])

    def run(picture=image, clip=video, tail=4):
        prompt = proc([[[1, 2], picture, clip, [tail]]], device=device)
        return checked(store, prompt).usage

    assert run().projected_misses == 2
    repeat = run()
    assert repeat.computed_tokens == repeat.projected_hits == repeat.projected_misses == 0

    # End on a resident video boundary. Independently append the raw clip
    # and its first timestamp together after a single text-and-image prefill.
    head = [[1, 2], image]
    _, cache = model.prefill(**proc([head], device=device))
    chunk = model.prefill_suffix(proc([[video]], device=device), cache)
    boundary = checked(store, proc([[*head, video]], device=device))
    assert boundary.usage.computed_tokens == 0
    with torch.no_grad():
        compare(model.lm_head(chunk.last_hidden_state[:, -1]), chunk.past_key_values,
                (boundary.logits, boundary.cache))

    changed = run(tail=5)
    assert changed.matched_images == changed.matched_videos == (1,)
    assert changed.computed_tokens == 1 and changed.projected_hits == 0
    # A changed second timestamp invalidates the entire video decoder
    # state. The tower projection still depends on the original pixels.
    relabelled = run(clip=replace(video, timestamps=[[7], [8, 10]]))
    assert relabelled.matched_images == (1,) and relabelled.matched_videos == (0,)
    assert relabelled.projected_hits == 1 and relabelled.projected_misses == 0
    frames = video.frames.clone()
    frames[-1].neg_()
    edited = run(clip=replace(video, frames=frames))
    assert edited.matched_tokens == relabelled.matched_tokens
    assert edited.projected_misses == 1 and edited.projected_hits == 0
    swapped = run(picture=-image)
    assert swapped.matched_tokens == (2,) and swapped.matched_images == (0,)
    assert swapped.projected_misses == swapped.projected_hits == 1


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_padding_and_selected_decode(device):
    model, proc = build(device)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=3, packed_kv=False)
    row = [[3], torch.randn(3, 16, 24), [8]]
    checked(store, proc([row], device=device))
    batch = proc([row, [[4, 5, 6, 7]], [*row[:-1], [10, 11, 12]], row], device=device)
    for name in ("input_ids", "attention_mask"):
        batch[name][0] = batch[name][0].roll(-2)
        batch[name][1] = batch[name][1].roll(2)
    result = checked(store, batch)
    assert result.usage.matched_tokens == (10, 0, 9, 10)
    hit = checked(store, batch)
    assert hit.usage.computed_tokens == 0
    indices = torch.tensor([2, 0, 1, 0], device=device)
    suffix = torch.tensor([[6, 7], [4, 5], [2, 1], [9, 8]], device=device)
    _, fresh = model.prefill(**batch)
    compare(*model.decode(suffix, hit.cache.select(indices)), model.decode(suffix, fresh.select(indices)))


@pytest.mark.parametrize("kernel", [1, 4])
def test_exact_budget_and_no_orphans_after_oversized_edge(kernel):
    model, proc = build(kernel=kernel)
    first = [1, 2, 3]

    def edge_size(tokens):
        logits, cache = model.prefill(**proc([[tokens]]))
        return cache.kv.nbytes + model.config.text_config.hidden_size * logits.element_size()

    root, short = edge_size(first), edge_size([4])
    store = MultimodalPrefixCache(model, max_bytes=root + short, block_size=3)
    # The middle block cannot fit. Its short child would fit on its own.
    long = proc([[first + [4, 5, 6, 7]]])
    assert checked(store, long).usage.matched_tokens == (0,)
    assert checked(store, long).usage.matched_tokens == (3,)
    assert store.info().blocks == 1 and store.info().tensor_bytes == root
    for token in (4, 5, 4):
        assert checked(store, proc([[first + [token]]])).usage.matched_tokens == (3,)
        assert store.info().tensor_bytes == root + short
    assert store.info().blocks == 2 and store.info().evictions == 2


def test_isolation_clear_and_revision_with_independent_media_budget():
    model, proc = build()
    prompt = proc([[[2, 3], torch.randn(3, 8, 8), [4]]])
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    for namespace in ("a", "b"):
        usage = checked(store, prompt, namespace).usage
        assert usage.matched_tokens == (0,) and usage.projected_misses == 1
    assert store.feature_info().images == 2
    store.clear(namespace="a")
    assert store.feature_info().images == 1
    assert checked(store, prompt, "b").usage.computed_tokens == 0
    assert checked(store, prompt).usage.projected_misses == 1
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    updated = checked(store, prompt).usage
    assert updated.matched_tokens == (0,) and updated.projected_misses == 1
    assert store.info().invalidations == 1 and store.feature_info().images == 1
    store.clear()
    assert store.info().tensor_bytes == store.feature_info().tensor_bytes == 0

    tiny = MultimodalPrefixCache(model, max_bytes=1, max_feature_bytes=1 << 16)
    assert checked(tiny, prompt).usage.projected_misses == 1
    again = checked(tiny, prompt).usage
    assert tiny.info().blocks == 0 and again.matched_tokens == (0,) and again.projected_hits == 1
