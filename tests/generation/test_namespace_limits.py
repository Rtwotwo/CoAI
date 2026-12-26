"""Exercise both recency orders using real compact, packed and recurrent prefixes."""

import random

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor, Qwen3_5Processor
from coai.generation import MultimodalPrefixCache, NamespaceInfo


def build(hybrid=False):
    torch.manual_seed(157)
    config = AutoConfig.for_model("qwen3_5" if hybrid else "llava_next")
    processor = Qwen3_5Processor(config) if hybrid else LlavaNextProcessor(config)
    return AutoModelForImageTextToText.from_config(config).eval(), processor


def check_charges(store, namespaces):
    rows = [store.namespace_info(name) for name in namespaces]
    totals = (store.info(), store.feature_info(), store.tile_info())
    assert sum(r.tensor_bytes for r in rows) == sum(s.tensor_bytes for s in totals)
    for value, info in zip(("kv_bytes", "feature_bytes", "tile_bytes"), totals, strict=True):
        assert sum(getattr(row, value) for row in rows) == info.tensor_bytes <= info.max_bytes
    assert sum(row.blocks for row in rows) == totals[0].blocks
    assert sum(row.features for row in rows) == totals[1].images
    assert sum(row.tiles for row in rows) == totals[2].tiles


def checked(store, prompt, namespace):
    result = store.prefill(prompt, namespace=namespace)
    expected, fresh = store.model.prefill(**prompt)
    torch.testing.assert_close(result.logits, expected, atol=1e-5, rtol=3e-5)
    assert torch.equal(result.cache.next_position, fresh.next_position)
    for layer, target in zip(result.cache.kv.layers, fresh.kv.layers, strict=True):
        torch.testing.assert_close(layer, target, atol=1e-5, rtol=3e-5)
    return result


@pytest.mark.parametrize("hybrid,options", [
    (False, {"coalesce_kv": True}),
    (False, {"packed_kv": False}),
    (True, {"hybrid_policy": "adaptive"}),
    (True, {"hybrid_policy": "all"}),
    (True, {"hybrid_policy": "media", "max_prefill_tokens": 4}),
])
def test_two_session_bounds_protect_idle_prompt_and_issued_history(hybrid, options):
    model, processor = build(hybrid)
    prompts = [processor([[[1], torch.randn(3, 16, 16), [2, i, 4]]]) for i in range(10, 17)]
    sizes = dict(max_bytes=1 << 24, block_size=2, max_feature_bytes=1 << 20,
                 max_tile_bytes=0 if hybrid else 1 << 20)
    probe = MultimodalPrefixCache(model, **sizes, **options)
    first = checked(probe, prompts[0], "probe")
    charged = probe.namespace_info("probe")
    assert charged.blocks and charged.features
    for local in (False, True):
        caps = dict(max_namespace_bytes=charged.kv_bytes, max_namespace_feature_bytes=charged.feature_bytes,
                    max_namespace_tile_bytes=charged.tile_bytes) if local else {}
        store = MultimodalPrefixCache(
            model, block_size=2, max_bytes=charged.kv_bytes * 2, max_feature_bytes=charged.feature_bytes * 2,
            max_tile_bytes=charged.tile_bytes * 2, **caps, **options,
        )
        a = checked(store, prompts[0], "quiet")
        for prompt in prompts:
            noisy = checked(store, prompt, "noisy")
            if prompt is prompts[0]:
                assert noisy.usage.matched_tokens == (0,) and not noisy.usage.projected_hits
            if local:
                assert store.namespace_info("quiet") == charged
                usage = store.namespace_info("noisy")
                assert usage.kv_bytes <= charged.kv_bytes
                assert usage.feature_bytes <= charged.feature_bytes and usage.tile_bytes <= charged.tile_bytes
            check_charges(store, ("quiet", "noisy"))
        assert store.info().evictions and store.feature_info().evictions
        reused = checked(store, prompts[0], "quiet")
        assert (reused.usage.computed_tokens == 0) is local
        store.clear(namespace="noisy")
        assert store.namespace_info("noisy").tensor_bytes == 0
        check_charges(store, ("quiet",))
        store.clear()
        assert store.namespace_info("quiet") == NamespaceInfo(0, 0, 0, 0, 0, 0)
        # An issued cache remains valid after both eviction and manual clearing.
        tokens = torch.tensor([[5, 6]])
        torch.testing.assert_close(model.decode(tokens, a.cache)[0], model.decode(tokens, first.cache)[0])


@pytest.mark.parametrize("hybrid", [False, True])
def test_global_eviction_partial_paths_and_short_lived_namespace_churn(hybrid):
    model, processor = build(hybrid)
    rng = random.Random(53)
    prompts = [processor([[[1, 2, 3, 4, i, 7, 9, 11, 13]]]) for i in range(5, 12)]
    options = {"hybrid_policy": "adaptive"} if hybrid else {"coalesce_kv": True}
    probe = MultimodalPrefixCache(model, max_bytes=1 << 21, block_size=2, **options)
    probe.prefill(prompts[0], namespace="probe")
    size = probe.info().tensor_bytes
    store = MultimodalPrefixCache(model, max_bytes=2 * size, max_namespace_bytes=size + 5,
                                   block_size=2, **options)
    names = ["A", "B", "C", "D"]
    for _ in range(45):
        name = rng.choice(names)
        if rng.random() < .12:
            store.clear(namespace=name)
        else:
            checked(store, rng.choice(prompts), name)
        check_charges(store, names)
        assert all(store.namespace_info(key).kv_bytes <= size + 5 for key in names)
    assert store.info().evictions > 0
    with torch.no_grad():
        model.embedding.weight[1].add_(.5)
    checked(store, prompts[1], "D")
    assert store.info().invalidations == 1
    check_charges(store, ["D"])


def test_zero_retention_is_independent_of_global_capacity():
    model, processor = build()
    store = MultimodalPrefixCache(
        model, max_bytes=1 << 20, max_feature_bytes=1 << 20, max_tile_bytes=1 << 20,
        max_namespace_bytes=0, max_namespace_feature_bytes=0, max_namespace_tile_bytes=0,
        coalesce_kv=True,
    )
    prompt = processor([[[1], torch.randn(3, 16, 32), [2]]])
    for _ in range(2):
        usage = checked(store, prompt, "account").usage
        assert not usage.matched_tokens[0] and usage.projected_misses and usage.tile_misses
        assert not store.namespace_info("account").tensor_bytes
    assert store.feature_info().bypasses and store.tile_info().bypasses
    for name in ("max_namespace_bytes", "max_namespace_feature_bytes", "max_namespace_tile_bytes"):
        for invalid in (True, -1, 0.1, 1025):
            with pytest.raises(ValueError, match=name):
                MultimodalPrefixCache(model, max_bytes=1024, max_feature_bytes=1024, max_tile_bytes=1024,
                                      **{name: invalid})
    with pytest.raises(ValueError, match="namespace"):
        store.namespace_info(" ")
