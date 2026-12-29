"""Vision-only reuse must never cross a bidirectional question boundary."""

from dataclasses import asdict

import pytest
import torch

from coai import LoopVLConfig, LoopVLForConditionalGeneration, LoopVLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.harness.kv.prefix_benchmark import compare_prefix


def setup(device="cpu", *, budget=65536, kv=2**21):
    torch.manual_seed(719)
    cfg = LoopVLConfig()
    model = LoopVLForConditionalGeneration(cfg).eval().to(device)
    with torch.no_grad():
        model.language_model.model.visual_gate.out_proj.weight.normal_(std=0.32)
    cache = MultimodalPrefixCache(model, max_bytes=kv, max_feature_bytes=budget, block_size=1)
    return model, LoopVLProcessor(cfg), cache, MultimodalHarness(model)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_reuse_only_independent_features_when_question_changes(device):
    model, proc, store, harness = setup(device)
    a, b = torch.rand(3, 8, 12), torch.rand(3, 8, 8)
    requests = []

    def pack(word):
        return proc([[word, 10], [], [6], [1, 2, 3]], images=[[a, a, b], [a], [], [a]], device=device)

    def record(module, args):
        requests.append(len(args[1]))

    def prepare(batch):
        with model.vision_encoder.register_forward_pre_hook(record):
            state = harness.prepare(batch, prefix_cache=store, namespace="red")
        compare_prefix(model, batch, state)
        return state

    first = prepare(pack(4))
    assert requests == [2]
    assert first.reuse.projected_misses == 2 and first.reuse.coalesced_images == 1
    assert first.reuse.projected_hits == 2
    assert first.reuse.matched_images == (0, 0, 0, 0)
    assert first.cache.next_position[1].item() == 3
    size = store.feature_info().tensor_bytes
    assert size == (6 + 4) * model.config.text_config.hidden_size * 4
    # Returned rows are private, including the exact-hit path.
    with torch.no_grad():
        first.cache.kv.layers[0]["value"].zero_()
    same = prepare(pack(4))
    assert same.reuse.computed_tokens == 0 and not same.reuse.projected_hits
    assert same.reuse.matched_images == (3, 1, 0, 1)
    changed = prepare(pack(5))
    assert changed.reuse.projected_hits == 3 and not changed.reuse.projected_misses
    assert changed.reuse.matched_tokens[0] == 0
    assert not torch.allclose(changed.cache.kv.layers[-1]["key"][0], same.cache.kv.layers[-1]["key"][0])
    assert requests == [2]
    choices = torch.randint(3, 100, (4, 3, 4), device=device)
    target = harness.teacher_force(pack(5), choices)
    for shared in (True, False):
        scores = harness.score(changed, choices, shared=shared)
        torch.testing.assert_close(scores.log_probs, target.log_probs, atol=9e-6, rtol=1e-5)
    plain = model.generate(**pack(5), max_new_tokens=3)
    hot = model.generate(**pack(5), max_new_tokens=3, prefix_cache=store, namespace="red")
    assert torch.equal(hot, plain)


def test_resize_grid_order_and_content_participate_in_identity():
    model, proc, store, harness = setup()
    a = torch.zeros(3, 8, 12)
    b = torch.ones(3, 8, 12)

    def evaluate(images):
        prompt = proc([[8, 10]], images=[images])
        state = harness.prepare(prompt, prefix_cache=store, namespace="test")
        compare_prefix(model, prompt, state)
        return state.reuse

    assert evaluate([a, b]).projected_misses == 2
    assert evaluate([b, a]).matched_tokens == (0,)
    # Same bytes and marker count, different spatial geometry.
    rotated = evaluate([a.transpose(1, 2), b])
    assert rotated.matched_tokens == (0,) and rotated.projected_misses == 1
    assert rotated.projected_hits == 1
    a[:, 0, 0] = 1
    assert evaluate([a, b]).projected_misses == 1
    assert store.feature_info().images == 4


def test_independent_budgets_eviction_and_no_resident_tensors_after_clear():
    model, proc, store, harness = setup(budget=4 * 64 * 4, kv=1)
    a, b, large = torch.rand(3, 8, 8), torch.rand(3, 8, 8), torch.rand(3, 12, 8)

    def call(items, name="test"):
        prompt = proc([[8, 9]], images=[items])
        state = harness.prepare(prompt, prefix_cache=store, namespace=name)
        compare_prefix(model, prompt, state)
        assert store.info().tensor_bytes == 0
        info = store.feature_info()
        assert info.tensor_bytes <= info.max_bytes
        return state.reuse

    assert call([a, a, b]).coalesced_images == 1
    assert store.feature_info().evictions == 1
    assert call([b]).projected_hits == 1
    assert call([large]).projected_misses == 1
    assert store.feature_info().bypasses == 1
    assert call([b]).projected_hits == 1
    assert call([b], "other").projected_hits == 0
    store.clear(namespace="test")
    assert store.feature_info().images == 1
    store.clear()
    assert store.feature_info().tensor_bytes == 0
    assert call([b], "other").projected_misses == 1


def test_cross_session_invalidations_and_malformed_hit():
    model, proc, store, harness = setup()
    prompt = proc([[4, 5]], images=[[torch.rand(3, 8, 8)]])

    def call(ns="one", **changes):
        return harness.prepare({**prompt, **changes}, prefix_cache=store, namespace=ns)

    call()
    assert call("two").reuse.projected_misses == 1
    assert store.info().blocks == store.feature_info().images == 2
    store.clear(namespace="one")
    assert call("two").reuse.computed_tokens == 0
    assert call().reuse.projected_misses == 1
    with torch.no_grad():
        model.projector.fc1.bias.mul_(0.9)
    fresh = call()
    assert fresh.reuse.projected_misses == 1 and fresh.reuse.matched_tokens == (0,)
    assert store.info().invalidations == 1 and store.feature_info().images == 1
    info = asdict(store.feature_info())
    for change in (dict(token_type_ids=torch.ones_like(prompt["input_ids"])),
                   dict(grids=((1, 5, 1),)), dict(header_lengths=(1,)), dict(image_counts=(2,))):
        with pytest.raises(ValueError):
            call(**change)
    assert info == asdict(store.feature_info())
    with pytest.raises(ValueError):
        call("")
    with pytest.raises(ValueError):
        model.generate(**prompt, max_new_tokens=2, namespace="test")
    with pytest.raises(ValueError):
        MultimodalPrefixCache(model, max_bytes=123, max_feature_bytes=-1)


def test_image_only_rectangular_prompt_with_projection_cache_disabled():
    model, proc, store, harness = setup(budget=0)
    batch = proc([[]], images=[[torch.rand(3, 4, 16)]])
    for _ in range(2):
        result = harness.prepare(batch, prefix_cache=store, namespace="r")
        compare_prefix(model, batch, result)
        assert result.cache.next_position.item() == 4
    assert result.reuse.computed_tokens == 0
    assert not store.feature_info().images


def test_attention_backend_switch_invalidates_model_snapshots():
    attention = pytest.importorskip("torch.nn.attention")
    model, proc, store, harness = setup()
    batch = proc([[2, 3]], images=[[torch.randn(3, 4, 8)]])
    first = harness.prepare(batch, prefix_cache=store, namespace="a")
    if not torch.backends.cuda.flash_sdp_enabled():
        pytest.skip("Backend already disabled by the test runner")
    with attention.sdpa_kernel([attention.SDPBackend.MATH]):
        with pytest.raises(ValueError, match="Stale"):
            model.decode(torch.tensor([[2]]), first.cache)
        result = harness.prepare(batch, prefix_cache=store, namespace="a")
        assert result.reuse.projected_misses == 1 and result.reuse.matched_tokens == (0,)
    assert store.info().invalidations == 1
