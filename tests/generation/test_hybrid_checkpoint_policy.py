"""End-to-end invariants for sparse recurrent checkpoint placement.

https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
"""

import random

import pytest
import torch

from coai import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_5_vl import Video


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def setup_case(device="cpu", seed=350):
    torch.manual_seed(seed)
    config = Qwen3_5Config()
    return Qwen3_5ForConditionalGeneration(config).to(device).eval(), Qwen3_5Processor(config)


def store_for(model, policy, *, budget=1 << 20, limit=None, features=0):
    return MultimodalPrefixCache(
        model, max_bytes=budget, block_size=4, hybrid_policy=policy, max_prefill_tokens=limit,
        max_feature_bytes=features,
    )


def checked(store, inputs, namespace="local"):
    """Check visible attention columns, complete recurrence and continuation."""
    out = store.prefill(inputs, namespace=namespace)
    logits, cache = store.model.prefill(**inputs)
    torch.testing.assert_close(out.logits, logits, atol=2e-5, rtol=3e-5)
    assert torch.equal(out.cache.key_mask, cache.key_mask)
    assert torch.equal(out.cache.next_position, cache.next_position)
    for a, b in zip(out.cache.kv.layers, cache.kv.layers, strict=True):
        assert a.keys() == b.keys()
        for name, value in a.items():
            other = b[name]
            if name in ("key", "value"):
                value = value.transpose(1, 2)[cache.key_mask]
                other = other.transpose(1, 2)[cache.key_mask]
            torch.testing.assert_close(value, other, atol=2e-5, rtol=4e-5)
    suffix = torch.full((len(logits), 2), 13, device=logits.device, dtype=torch.long)
    actual, _ = store.model.decode(suffix, out.cache)
    expected, _ = store.model.decode(suffix, cache)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=4e-5)
    stats, detail = store.info(), store.hybrid_info()
    assert detail.checkpoints == stats.blocks
    assert detail.attention_bytes + detail.recurrent_bytes + detail.hidden_bytes == stats.tensor_bytes
    assert stats.tensor_bytes <= stats.max_bytes
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_new_branch_promotes_only_shared_blocks_and_never_rewrites_history(device):
    model, pack = setup_case(device)
    store = store_for(model, "adaptive")
    def item(last):
        return pack([[[*range(1, 12), last]]], device=device)
    original = checked(store, item(12))
    assert store.hybrid_info().decoder_calls == store.info().blocks == 1
    fork = checked(store, item(13))
    assert fork.usage.matched_tokens == (0,)
    detail = store.hybrid_info()
    assert (detail.checkpoints, detail.promotions, detail.replayed_tokens, detail.decoder_calls) == (3, 1, 8, 3)
    third = checked(store, item(14))
    assert third.usage.computed_tokens == 4
    assert store.hybrid_info().decoder_calls == 4
    replay = checked(store, item(12))
    assert replay.usage.computed_tokens == 0
    torch.testing.assert_close(original.cache.kv.layers, replay.cache.kv.layers, atol=0., rtol=0.)
    for layer in replay.cache.kv.layers:
        for value in layer.values():
            value.zero_()
    repaired = checked(store, item(12))
    torch.testing.assert_close(original.cache.kv.layers, repaired.cache.kv.layers, atol=0., rtol=0.)
    assert store.hybrid_info().decoder_calls == 4


def test_overlapping_logical_and_physical_ancestry():
    model, pack = setup_case()
    store = store_for(model, "adaptive", limit=5)
    def query(length):
        return checked(store, pack([[[*range(1, length + 1)]]]))
    # A registered short prompt can be an interior point on a different
    # physical path. The original path must survive all later promotions.
    original = query(20)
    assert query(12).usage.computed_tokens == 12
    assert query(8).usage.computed_tokens == 8
    assert query(16).usage.computed_tokens == 4
    assert query(24).usage.computed_tokens == 4
    assert store.hybrid_info().promotions == 3
    assert store.info().blocks == 5
    torch.testing.assert_close(query(20).cache.kv.layers, original.cache.kv.layers, rtol=0., atol=0.)


@pytest.mark.parametrize("policy", ["adaptive", "media"])
def test_media_boundaries_keep_complete_images_videos_and_private_namespaces(policy, monkeypatch):
    model, pack = setup_case()
    store = store_for(model, policy, limit=5, features=65536)
    image, frames = torch.rand(3, 16, 24), torch.rand(3, 3, 16, 16)
    video = Video(frames, timestamps=[[8], [11, 7]])
    def prompt(last, picture=image):
        return pack([[[4, 5], picture, [7, 8, 9], video, [12, last]]], return_mm_token_type_ids=True)
    calls = []
    original = model.prefill_suffix
    def record(inputs, previous):
        calls.append(inputs["input_ids"].size(1))
        return original(inputs, previous)
    monkeypatch.setattr(model, "prefill_suffix", record)
    first = checked(store, prompt(15))
    # The first timestamp precedes vision_start and remains a text ID.
    # The second timestamp falls between frames in the atomic video span.
    assert calls == [2, 8, 4, 14, 2]
    assert store.info().blocks == (3 if policy == "media" else 1)
    changed = checked(store, prompt(16))
    if policy == "media":
        assert changed.usage.matched_images == (1,) and changed.usage.matched_videos == (1,)
    else:
        assert changed.usage.matched_tokens == (0,) and changed.usage.projected_hits == 2
    reused = checked(store, prompt(17))
    assert reused.usage.computed_tokens == 2
    other = checked(store, prompt(15, image.flip(-1)))
    assert other.usage.matched_images == (0,) and other.usage.projected_misses == 1
    private = checked(store, prompt(15), "other")
    assert private.usage.matched_tokens == (0,) and private.usage.projected_hits == 0
    store.clear(namespace="local")
    assert checked(store, prompt(15), "other").usage.computed_tokens == 0
    assert checked(store, prompt(15)).usage.computed_tokens == first.usage.computed_tokens
    store.clear()
    assert store.info().tensor_bytes == store.hybrid_info().recurrent_bytes == 0
    assert not store._index._roots and not store._index._endpoints


@pytest.mark.parametrize("policy", ["adaptive", "media", "all"])
def test_repeated_eviction_and_prefix_miss_match_recomputation(policy):
    model, pack = setup_case()
    store = store_for(model, policy, budget=21500, limit=8)
    rng = random.Random(9)
    for _ in range(22):
        count = rng.choice([4, 8, 12, 16])
        ids = list(range(1, count + 1))
        if rng.random() < .7:
            ids[-1] = rng.randrange(16, 25)
        checked(store, pack([[ids]]), rng.choice(["A", "A", "B"]))
        if store._index is not None:
            assert len(store._index._endpoints) == store.info().blocks
    assert store.info().evictions > 0
    tiny = store_for(model, policy, budget=1, limit=8)
    checked(tiny, pack([[[*range(1, 21)]]]))
    assert tiny.info().blocks == tiny.info().evictions == 0


@pytest.mark.parametrize("policy", ["adaptive", "media"])
def test_stale_model_refresh_and_padding_in_a_multirow_batch(policy):
    model, pack = setup_case()
    data = pack([[[1, 2, 3, 4, 5, 6, 7]], [[1, 2, 3, 4]], [[1, 2, 3, 4, 5, 6, 7]]])
    store = store_for(model, policy)
    assert checked(store, data).usage.matched_tokens[-1] == 7
    assert checked(store, data).usage.computed_tokens == 0
    with torch.no_grad():
        model.embedding.weight[3].add_(.3)
    assert checked(store, data).usage.matched_tokens[0] == 0
    assert store.info().invalidations == 1


def test_terminal_only_reuses_full_endpoints_and_never_promotes():
    model, pack = setup_case()
    store = store_for(model, "terminal")

    def ask(ids):
        return checked(store, pack([[ids]]))

    ids = list(range(1, 13))
    assert ask(ids).usage.computed_tokens == 12
    assert ask(ids).usage.computed_tokens == 0
    assert ask([*ids[:-1], 21]).usage.computed_tokens == 12
    assert ask([*ids, 22, 23]).usage.computed_tokens == 2
    state = store.hybrid_info()
    assert state.checkpoints == state.decoder_calls == 3
    assert state.replayed_tokens == 8 and state.promotions == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision controls")
def test_convolution_precision_invalidates_visual_and_recurrent_state():
    model, pack = setup_case("cuda")
    store = store_for(model, "adaptive", features=1 << 18)
    prompt = pack([[[4], torch.rand(3, 16, 16), [6]]], device="cuda")
    original = store.prefill(prompt, namespace="private")
    assert store.prefill(prompt, namespace="private").usage.computed_tokens == 0
    conv = getattr(torch.backends.cudnn, "conv", None)
    owner, attr = (conv, "fp32_precision") if hasattr(conv, "fp32_precision") else (
        torch.backends.cudnn, "allow_tf32",
    )
    saved = getattr(owner, attr)
    changed = not saved if isinstance(saved, bool) else ("ieee" if saved == "tf32" else "tf32")
    try:
        setattr(owner, attr, changed)
        with pytest.raises(ValueError, match="stale"):
            model.decode(torch.tensor([[5]], device="cuda"), original.cache)
        fresh = store.prefill(prompt, namespace="private")
        assert fresh.usage.matched_tokens == (0,) and fresh.usage.projected_hits == 0
        assert store.info().invalidations == 1
    finally:
        setattr(owner, attr, saved)
    assert store.prefill(prompt, namespace="private").usage.matched_tokens == (0,)
    assert store.info().invalidations == 2


def test_invalid_hybrid_policy_is_rejected_before_prefill():
    model, _ = setup_case()
    with pytest.raises(ValueError, match="policy"):
        store_for(model, "unknown")
    for value in (0, 3, True, 4.0):
        with pytest.raises(ValueError, match="max_prefill_tokens"):
            store_for(model, "adaptive", limit=value)
    model.hybrid_prefix = False
    with pytest.raises(ValueError, match="recurrent"):
        store_for(model, "media")
    with pytest.raises(ValueError, match="recurrent"):
        store_for(model, "terminal")
    with pytest.raises(ValueError, match="hybrid"):
        store_for(model, "all").hybrid_info()
