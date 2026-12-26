"""Cross-request prefix matching, media boundaries and eviction invariants."""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video


def setup_model(device="cpu"):
    torch.manual_seed(41)
    cfg = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    return model, Qwen3VLProcessor(cfg), MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=4)


def compare(model, batch, result, atol=4e-6):
    logits, fresh = model.prefill(**batch)
    torch.testing.assert_close(result.logits, logits, atol=atol, rtol=2e-5)
    assert torch.equal(result.cache.key_mask, fresh.key_mask)
    assert torch.equal(result.cache.next_position, fresh.next_position)
    for a, b in zip(fresh.kv.layers, result.cache.kv.layers, strict=True):
        for name in a:
            torch.testing.assert_close(
                a[name].transpose(1, 2)[fresh.key_mask], b[name].transpose(1, 2)[fresh.key_mask],
                atol=atol, rtol=3e-5,
            )
    ids = torch.full((len(logits), 2), 4, device=logits.device)
    torch.testing.assert_close(model.decode(ids, result.cache)[0], model.decode(ids, fresh)[0],
                               atol=atol, rtol=2e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_changed_question_changed_media_and_atomic_video(device):
    model, processor, cache = setup_model(device)
    image = torch.randn(3, 16, 24)
    video = Video(torch.randn(3, 3, 8, 16), [[10], [11, 12]])
    row = [[1, 3], image, [9], video, [3, 6]]
    prompt = processor([row], device=device)
    first = cache.prefill(prompt, namespace="a")
    compare(model, prompt, first)
    assert first.usage.matched_tokens == (0,)
    first.cache.kv.layers[0]["value"].zero_()
    first.logits.zero_()
    hit = cache.prefill(prompt, namespace="a")
    assert hit.usage.computed_tokens == 0
    compare(model, prompt, hit)
    seen = []
    hook = model.model.visual.register_forward_hook(lambda *args: seen.append(1))
    batch = processor([[*row[:-1], [5, 4, 7]]], device=device)
    changed = cache.prefill(batch, namespace="a")
    assert seen == []
    assert changed.usage.matched_images == changed.usage.matched_videos == (1,)
    assert changed.usage.computed_tokens == 3
    compare(model, batch, changed)
    hook.remove()
    # Identical IDs do not imply an identical prefix. A different second
    # temporal group must invalidate the entire video, including frame zero.
    variants = [
        ([*row[:3], replace(video, frames=-video.frames), row[-1]], (1,), (0,)),
        ([*row[:3], replace(video, timestamps=[[10], [11, 13]]), row[-1]], (1,), (0,)),
        ([row[0], -image, *row[2:]], (0,), (0,)),
        ([row[0], image.transpose(1, 2), *row[2:]], (0,), (0,)),
    ]
    for parts, images, videos in variants:
        other = processor([parts], device=device)
        result = cache.prefill(other, namespace="a")
        assert result.usage.matched_images == images
        assert result.usage.matched_videos == videos
        compare(model, other, result)
    with pytest.raises(ValueError, match="Packed pixels"):
        cache.prefill({**prompt, "pixel_values": prompt["pixel_values"][:-1]}, namespace="a")


def test_batch_repacking_generation_and_prepared_harness():
    model, proc, store = setup_model()
    a = [[1], torch.rand(3, 16, 16), [2]]
    b = [[2, 1, 9]]
    store.prefill(proc([a]), namespace="one")
    batch = proc([b, a, a])
    for key in ("input_ids", "attention_mask"):
        batch[key][0] = batch[key][0].roll(2)
    same = store.prefill(batch, namespace="one")
    compare(model, batch, same)
    assert same.usage.matched_tokens == (0, 8, 8)
    harness = MultimodalHarness(model)
    prefix = harness.prepare(batch, prefix_cache=store, namespace="one")
    assert prefix.reuse.computed_tokens == 0
    candidates = torch.tensor([[[2, 3], [3, 4]]]).expand(3, -1, -1)
    torch.testing.assert_close(harness.score(prefix, candidates, shared=True).log_probs,
                               harness.teacher_force(batch, candidates).log_probs)
    assert torch.equal(model.generate(**batch, max_new_tokens=4),
                       model.generate(**batch, max_new_tokens=4, prefix_cache=store, namespace="one"))
    assert store.prefill(proc([a]), namespace="two").usage.matched_tokens == (0,)
    store.clear(namespace="one")
    assert store.prefill(proc([a]), namespace="two").usage.computed_tokens == 0
    assert store.prefill(proc([a]), namespace="one").usage.matched_tokens == (0,)


def test_eviction_pins_ancestors_and_respects_the_payload_limit():
    model, proc, store = setup_model()
    one = proc([[[1, 2, 3, 4]]])
    store.prefill(one, namespace="x")
    unit = store.info().tensor_bytes
    assert unit == 4 * 768 + 256
    tree = MultimodalPrefixCache(model, max_bytes=3 * unit, block_size=4)

    def call(*leaves):
        ids = [1, 2, 3, 4] + [x for leaf in leaves for x in [leaf] * 4]
        batch = proc([[ids]])
        result = tree.prefill(batch, namespace="tree")
        compare(model, batch, result)
        assert tree.info().tensor_bytes <= tree.info().max_bytes
        return result.usage.matched_tokens[0]

    assert [call(5), call(6), call(5), call(7)] == [0, 4, 8, 4]
    assert tree.info().evictions == 1
    assert call(6) == 4
    assert call(6, 7, 8) == 8
    assert call(6, 7, 8) == 12
    assert tree.info().tensor_bytes == tree.info().max_bytes
    tree.clear()
    assert tree.info().blocks == tree.info().tensor_bytes == 0
    tiny = MultimodalPrefixCache(model, max_bytes=1)
    compare(model, one, tiny.prefill(one, namespace="x"))
    assert tiny.info().blocks == 0


def test_invalidation_on_updates_precision_and_foreign_owner():
    model, proc, cache = setup_model()
    batch = proc([[[1, 5], torch.rand(3, 16, 16)]])
    harness = MultimodalHarness(model)
    with pytest.raises(ValueError, match="namespace"):
        harness.prepare(batch, prefix_cache=cache)
    prefix = harness.prepare(batch, prefix_cache=cache, namespace="x")
    with torch.no_grad():
        model.embedding.weight.add_(0.1)
    fresh = cache.prefill(batch, namespace="x")
    assert fresh.usage.matched_tokens == (0,) and cache.info().invalidations == 1
    compare(model, batch, fresh)
    with pytest.raises(ValueError, match="updated model"):
        harness.score(prefix, torch.tensor([[[2]]]))
    model.double()
    result = cache.prefill(batch, namespace="x")
    assert cache.info().invalidations == 2
    compare(model, batch, result)
    with pytest.raises(ValueError, match="different model"):
        MultimodalHarness(setup_model()[0]).prepare(batch, prefix_cache=cache, namespace="x")
    with pytest.raises(ValueError, match="eval mode"):
        model.train()
        cache.prefill(batch, namespace="x")
