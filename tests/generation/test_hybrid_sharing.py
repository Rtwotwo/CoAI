"""Check shared hybrid attention against full recomputation and physical storage.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
"""

from collections import defaultdict

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3_5Processor
from coai.generation import MultimodalPrefixCache
from coai.generation.prefix.hybrid_pages import HybridPagePool
from coai.models.vision_language.qwen3_5_vl import Video
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def fixture(family="qwen3_5", device="cpu", dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(431)
        model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval()
    model.to(device=device, dtype=dtype)
    processor = Qwen3_5Processor if family == "qwen3_5" else Qwen3_5MoeProcessor
    return model, processor(model.config)


def video_prompts(proc, device):
    rng = torch.Generator().manual_seed(7)
    frames = torch.randn(5, 3, 16, 24, generator=rng)
    image = torch.randn(3, 16, 24, generator=rng)
    for i in range(5):
        stamps = [[5], [6, 8] if i == 3 else [6], [7]]
        pixels = frames.clone()
        if i == 4:
            pixels[2].neg_()
        row = [list(range(32, 64)), image, [31], Video(pixels, stamps), [9, 10 + i]]
        yield proc([row], device=device)


def audit(store):
    """Count distinct allocations from tensor pointers without trusting the pool."""
    seen = defaultdict(dict)
    logical = unique = 0
    owners = {}
    for node in store._nodes.values():
        ns = node.key[0]
        charge = 0
        planes = [node.hidden] + [v for layer in node.layers for v in layer.values()]
        for page in node.pages:
            planes.extend(page.columns)
        for tensor in planes:
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if not pointer:
                continue
            assert owners.setdefault(pointer, ns) == ns
            assert tensor.nbytes == storage.nbytes()
            seen[ns][pointer] = storage.nbytes()
            charge += tensor.nbytes
        assert node.size == charge
        assert node.path_size == charge + (node.parent.path_size if node.parent else 0)
        logical += charge
    for ns, sizes in seen.items():
        payload = sum(sizes.values())
        assert payload == store.namespace_info(ns).kv_bytes
        unique += payload
    assert unique == store.info().tensor_bytes <= store.info().max_bytes
    assert logical - unique == store.hybrid_info().shared_attention_bytes
    return unique


def verify(store, prompt, ns="a"):
    result = store.prefill(prompt, namespace=ns)
    logits, state = store.model.prefill(**prompt)
    torch.testing.assert_close(result.logits, logits, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(result.cache.kv.layers, state.kv.layers, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(result.cache.key_mask, state.key_mask)
    torch.testing.assert_close(result.cache.next_position, state.next_position)
    audit(store)
    return result


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("policy", ["all", "terminal", "adaptive", "media", "bounded", "budgeted"])
@torch.no_grad()
def test_video_replay_returns_private_exact_states_after_different_edits(family, device, policy):
    model, proc = fixture(family, device)
    prompts = list(video_prompts(proc, device))
    opts = {"max_replay_tokens": 12} if policy in ("bounded", "budgeted") else {}
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=1 << 22, hybrid_policy=policy, share_hybrid_kv=True,
        video_granularity="group", max_prefill_tokens=16, max_feature_bytes=1 << 16, **opts,
    )
    originals = [verify(store, prompt) for prompt in prompts]
    if policy == "terminal":
        detail = store.hybrid_info()
        assert detail.shared_attention_bytes > 0
        assert detail.page_references > detail.attention_pages
    for initial, prompt in zip(originals, prompts, strict=True):
        hit = verify(store, prompt)
        assert hit.usage.computed_tokens == 0
        torch.testing.assert_close(hit.logits, initial.logits, rtol=0., atol=0.)
        torch.testing.assert_close(hit.cache.kv.layers, initial.cache.kv.layers, rtol=0., atol=0.)
        for layer in hit.cache.kv.layers:
            for tensor in layer.values():
                tensor.zero_()
    held = verify(store, prompts[0])
    assert verify(store, prompts[0], "b").usage.matched_tokens == (0,)
    store.clear(namespace="a")
    assert store.namespace_info("a").tensor_bytes == 0
    assert verify(store, prompts[0], "b").usage.computed_tokens == 0
    store.clear()
    assert audit(store) == 0 and store.hybrid_info().attention_pages == 0
    ids = torch.tensor([[33, 34]], device=device)
    answer, history = model.decode(ids, held.cache)
    reference, expected = model.decode(ids, originals[0].cache)
    torch.testing.assert_close(answer, reference, rtol=0., atol=0.)
    torch.testing.assert_close(history.kv.layers, expected.kv.layers, rtol=0., atol=0.)


@pytest.mark.parametrize("eviction", ["lru", "lfu", "fifo", "tlru"])
@pytest.mark.parametrize("local", [False, True])
@torch.no_grad()
def test_eviction_charges_last_owner_and_recycled_page_exactly_once(eviction, local):
    model, proc = fixture()
    prompts = [proc([[[*range(32, 47), last]]]) for last in range(50, 57)]
    options = dict(block_size=4, hybrid_policy="terminal", share_hybrid_kv=True,
                   eviction_policy=eviction)
    if eviction == "tlru":
        options["tail_threshold_tokens"] = 5
    probe = MultimodalPrefixCache(model, max_bytes=1 << 20, **options)
    verify(probe, prompts[0])
    one = probe.info().tensor_bytes
    verify(probe, prompts[1])
    two = probe.info().tensor_bytes
    assert one < two < 2 * one
    for limit, target in ((one, 1), (two - 1, 1), (two, 2)):
        store = MultimodalPrefixCache(model, max_bytes=limit * 2 if local else limit,
                                       max_namespace_bytes=limit if local else None, **options)
        if local:
            verify(store, prompts[0], "b")
        for i, prompt in enumerate(prompts):
            verify(store, prompt)
            assert store.namespace_info("a").blocks == min(target, i + 1)
            assert store.namespace_info("a").kv_bytes <= limit
            assert store.hybrid_info().reused_page_bytes > 0 or not i
        assert store.info().evictions == len(prompts) - target
        assert verify(store, prompts[-1]).usage.computed_tokens == 0
        if local:
            assert verify(store, prompts[0], "b").usage.computed_tokens == 0


def test_eviction_followed_by_allocation_failure_does_not_pin_an_orphan(monkeypatch):
    model, proc = fixture()
    options = dict(block_size=4, hybrid_policy="terminal", share_hybrid_kv=True)
    first = proc([[[*range(32, 48)]]])
    other = proc([[[*range(32, 47), 87]]])
    probe = MultimodalPrefixCache(model, max_bytes=1 << 20, **options)
    verify(probe, first)
    cache = MultimodalPrefixCache(model, max_bytes=probe.info().tensor_bytes, **options)
    verify(cache, first)

    def fail(*args):
        raise RuntimeError("injected allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(HybridPagePool, "allocate", fail)
        with pytest.raises(RuntimeError, match="injected"):
            cache.prefill(other, namespace="a")
    assert audit(cache) == 0
    assert verify(cache, first).usage.matched_tokens == (0,)


def test_weight_change_invalidates_index_and_recurrent_history_together():
    model, proc = fixture()
    cache = MultimodalPrefixCache(model, block_size=4, hybrid_policy="terminal",
                                   share_hybrid_kv=True, max_bytes=1 << 20)
    first, second, *_ = list(video_prompts(proc, "cpu"))
    verify(cache, first)
    verify(cache, second)
    assert cache.hybrid_info().shared_attention_bytes > 0
    with torch.no_grad():
        model.embedding.weight[32].add_(.05)
    assert verify(cache, first).usage.matched_tokens == (0,)
    assert cache.hybrid_info().shared_attention_bytes == 0
    assert cache.info().invalidations == 1
    for option in (1, None, "yes"):
        with pytest.raises(ValueError, match="share_hybrid_kv"):
            MultimodalPrefixCache(model, max_bytes=500, share_hybrid_kv=option)
    model.hybrid_prefix = False
    with pytest.raises(ValueError, match="share_hybrid_kv"):
        MultimodalPrefixCache(model, max_bytes=500, share_hybrid_kv=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA streams")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_cross_stream_ownership_outlives_writer_and_cache(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires native BF16")
    model, proc = fixture(device="cuda", dtype=dtype)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    first, other = [proc([[[*range(32, 47), i]]], device="cuda") for i in (49, 50)]
    ids = torch.tensor([[51, 52]], device="cuda")
    a.wait_stream(torch.cuda.current_stream())
    b.wait_stream(torch.cuda.current_stream())
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=4, hybrid_policy="terminal",
                                   share_hybrid_kv=True)
    with torch.cuda.stream(a):
        source = cache.prefill(first, namespace="tenant")
    with torch.cuda.stream(b):
        branch = cache.prefill(other, namespace="tenant")
        assert cache.hybrid_info().shared_attention_bytes > 0
    with torch.cuda.stream(a):
        hit = cache.prefill(other, namespace="tenant")
        handoff = hit.handoff()
        cache.clear()
    with torch.cuda.stream(b):
        result = handoff.acquire()
        actual = model.decode(ids, result.cache)
        expected = model.decode(ids, branch.cache)
    torch.cuda.current_stream().wait_stream(b)
    torch.cuda.current_stream().wait_stream(a)
    assert source.usage.computed_tokens == 16 and hit.usage.computed_tokens == 0
    torch.testing.assert_close(result.logits, branch.logits, rtol=0., atol=0.)
    torch.testing.assert_close(result.cache.kv.layers, branch.cache.kv.layers, rtol=0., atol=0.)
    torch.testing.assert_close(actual[0], expected[0], rtol=0., atol=0.)
    torch.testing.assert_close(actual[1].kv.layers, expected[1].kv.layers, rtol=0., atol=0.)
