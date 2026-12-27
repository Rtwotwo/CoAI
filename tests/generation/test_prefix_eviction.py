"""Check decoder leaf selection against exact branch histories and byte charges.

https://arxiv.org/abs/2510.15152
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/evict_policy.py
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor, Qwen3_5Processor
from coai.generation import MultimodalPrefixCache


POLICIES = ("lru", "fifo", "lfu", "tlru")


def _model(hybrid=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(273)
        config = AutoConfig.for_model("qwen3_5" if hybrid else "llava_next")
        processor = (Qwen3_5Processor if hybrid else LlavaNextProcessor)(config)
        return AutoModelForImageTextToText.from_config(config).eval(), processor


def _options(policy):
    if policy == "tlru":
        return dict(eviction_policy=policy, tail_threshold_tokens=6, next_prompt_tokens=2)
    return dict(eviction_policy=policy)


def _check(store, data, namespace="session", collective=False):
    result = store.prefill(data, namespace=namespace, batch_dense=collective)
    scores, expected = store.model.prefill(**data)
    torch.testing.assert_close(result.logits, scores, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(result.cache.next_position, expected.next_position)
    torch.testing.assert_close(result.cache.key_mask, expected.key_mask)
    for actual, reference in zip(result.cache.kv.layers, expected.kv.layers, strict=True):
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)
    info = store.info()
    assert info.tensor_bytes <= info.max_bytes
    nodes = set(store._nodes.values())
    assert info.blocks == len(nodes) and info.tensor_bytes == sum(node.size for node in nodes)
    leaves = {n for n in nodes if not n.children}
    assert len(leaves) == len(store._leaves)
    for node in nodes:
        assert node.children == sum(child.parent is node for child in nodes)
        assert node.parent is None or node.parent in nodes
    if store.eviction_policy != "lru" and leaves:
        assert store._leaves.first() is min(leaves, key=store._policy.rank)
        for name, queue in store._budget._candidates.items():
            local = [node for node in leaves if node.key[0] == name]
            assert len(local) == len(queue)
            assert queue.first() is min(local, key=store._policy.rank)
    return result


def _unit(model, processor):
    probe = MultimodalPrefixCache(model, max_bytes=1 << 24, block_size=4)
    probe.prefill(processor([[[33] * 4]]), namespace="unit")
    assert probe.info().blocks == 1
    return probe.info().tensor_bytes


@pytest.mark.parametrize("policy,expected", [
    ("lru", 0), ("fifo", 0), ("lfu", 4), ("tlru", 0),
])
@pytest.mark.parametrize("local", [False, True])
def test_frequency_protects_repeated_older_leaf(policy, expected, local):
    model, processor = _model()
    unit = _unit(model, processor)
    options = dict(max_namespace_bytes=2 * unit) if local else {}
    store = MultimodalPrefixCache(model, block_size=4, max_bytes=(3 if local else 2) * unit,
                                  **options, **_options(policy))
    hot, recent, arrival = (processor([[[i] * 4]]) for i in (31, 32, 33))
    if local:
        _check(store, arrival, "other")
    for prompt in (hot, hot, recent, arrival):
        _check(store, prompt)
    assert store.info().evictions == 1
    assert _check(store, hot).usage.matched_tokens == (expected,)
    if local:
        assert _check(store, arrival, "other").usage.matched_tokens == (4,)


@pytest.mark.parametrize("policy", POLICIES)
def test_fifo_uses_original_insertion_time_even_after_a_hit(policy):
    model, processor = _model()
    store = MultimodalPrefixCache(model, block_size=4, max_bytes=2 * _unit(model, processor),
                                  **_options(policy))
    first, second, third = (processor([[[i] * 4]]) for i in (33, 34, 35))
    for data in (first, second, first, third):
        _check(store, data)
    assert _check(store, first).usage.matched_tokens == ((0,) if policy == "fifo" else (4,))


@pytest.mark.parametrize("coalesced", [False, True])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("policy", ["lru", "tlru"])
def test_tail_removal_keeps_the_older_short_history(policy, local, coalesced):
    # With an eight-token edge, dropping the older prompt would leave
    # eight uncached tokens. Only the last four tokens of the recent
    # prompt fit the tolerated slack (six minus two incoming tokens).
    model, processor = _model()
    short, long, newcomer = (processor([[[i] * n]]) for i, n in ((41, 8), (42, 12), (43, 4)))
    probe = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=8)
    for prompt in (short, long):
        probe.prefill(prompt, namespace="size")
    cap = probe.info().tensor_bytes
    assert probe.info().blocks == 3
    store = MultimodalPrefixCache(
        model, max_bytes=cap * (2 if local else 1), max_namespace_bytes=cap if local else None,
        block_size=8, coalesce_kv=coalesced, **_options(policy),
    )
    first = _check(store, short)
    _check(store, long)
    _check(store, newcomer)
    assert store.info().evictions == 1
    assert _check(store, short).usage.matched_tokens == ((8,) if policy == "tlru" else (0,))
    expected = model.prefill(**short)[1]
    for old, fresh in zip(first.cache.kv.layers, expected.kv.layers, strict=True):
        torch.testing.assert_close(old, fresh)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("hybrid", [False, True])
def test_forked_paths_namespace_cleanup_and_model_invalidation(policy, hybrid):
    model, processor = _model(hybrid)
    settings = (dict(hybrid_policy="adaptive", max_prefill_tokens=8) if hybrid
                else dict(coalesce_kv=True))
    image = torch.zeros(3, 16, 16)
    requests = [processor([[[32] * 5, image, [a] * 4, [b] * 8]])
                for a, b in ((33, 42), (33, 43), (34, 41), (34, 44))]
    probe = MultimodalPrefixCache(model, max_bytes=1 << 24, block_size=4, **settings)
    _check(probe, requests[0])
    cap = probe.info().tensor_bytes
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=2 * cap, max_namespace_bytes=cap + cap // 2,
        max_feature_bytes=65536, **settings, **_options(policy),
    )
    for step in range(12):
        session = "alpha" if step % 3 else "beta"
        _check(store, requests[step % 4], session)
        assert store.namespace_info(session).kv_bytes <= cap + cap // 2
    assert store.info().evictions > 0
    store.clear(namespace="beta")
    assert store.namespace_info("beta").tensor_bytes == 0
    assert _check(store, requests[0], "beta").usage.matched_tokens == (0,)
    with torch.no_grad():
        next(model.parameters()).add_(0.001)
    assert _check(store, requests[0], "beta").usage.matched_tokens == (0,)
    assert store.info().invalidations == 1
    assert store.namespace_info("alpha").tensor_bytes == 0
    store.clear()
    assert not store._leaves and not store._budget._candidates


@pytest.mark.parametrize("policy", POLICIES)
def test_dense_right_padded_promotion_and_disabled_residency(policy):
    model, processor = _model()
    data = processor([[[28] * 8], [[28] * 4 + [29] * 4]])
    for ceiling in (None, 0):
        store = MultimodalPrefixCache(
            model, block_size=4, max_bytes=1 << 18, coalesce_kv=True,
            max_namespace_bytes=ceiling, **_options(policy),
        )
        for _ in range(2):
            result = _check(store, data, collective=True)
        if ceiling == 0:
            assert not store.info().tensor_bytes and not store._leaves
            assert not any(result.usage.matched_tokens)
        else:
            assert result.usage.matched_tokens == (8, 8)
            assert store.info().blocks == 3
            assert len(store._leaves) == 2
