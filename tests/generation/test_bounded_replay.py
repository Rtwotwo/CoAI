"""Cross-request replay at actual Qwen3.5 block and memory boundaries.

The oracle reruns the full prompt and continuation without a prefix store.
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3_5Processor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_5_vl import Video
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def pair(family="qwen3_5", device="cpu", recurrent_only=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(910)
        cfg = AutoConfig.for_model(family)
        if recurrent_only:
            text = cfg.text_config
            cfg = replace(cfg, text_config=replace(
                text, layer_types=("linear_attention",) * text.num_hidden_layers,
            ))
        model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    processor = Qwen3_5Processor if family == "qwen3_5" else Qwen3_5MoeProcessor
    return model, processor(cfg)


def cache(model, policy="bounded", replay=4, limit=1 << 20, **kw):
    return MultimodalPrefixCache(
        model, block_size=4, hybrid_policy=policy, max_replay_tokens=replay, max_bytes=limit, **kw,
    )


@torch.no_grad()
def verify(store, request, namespace="a"):
    result = store.prefill(request, namespace=namespace)
    logits, state = store.model.prefill(**request)
    torch.testing.assert_close(result.logits, logits, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(result.cache.next_position, state.next_position)
    torch.testing.assert_close(result.cache.key_mask, state.key_mask)
    torch.testing.assert_close(result.cache.kv.layers, state.kv.layers, atol=3e-5, rtol=3e-5)
    ids = logits.new_full((1, 3), 53, dtype=torch.long)
    scores, continued = store.model.decode(ids, result.cache)
    target, expected = store.model.decode(ids, state)
    torch.testing.assert_close(scores, target, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(continued.kv.layers, expected.kv.layers, atol=3e-5, rtol=3e-5)
    return result


def sizes(model, request):
    """Measure actual tensor shapes in a one-checkpoint history."""
    store = cache(model, replay=10**9)
    result = store.prefill(request, namespace="probe")
    info = store.hybrid_info()
    assert info.checkpoints == 1
    recurrent = sum(
        t.numel() * t.element_size() for layer in result.cache.kv.layers
        if "memory" in layer for t in layer.values()
    )
    assert info.recurrent_bytes == recurrent
    return info.attention_bytes, recurrent + info.hidden_bytes, recurrent


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_every_edit_boundary_obeys_the_resident_bound_and_restores_one_matrix(family, device):
    model, proc = pair(family, device)
    ids = list(range(32, 64))
    source = proc([[ids]], device=device)
    store = cache(model, max_prefill_tokens=4)
    original = verify(store, source)
    first = store.hybrid_info()
    assert (first.checkpoints, first.decoder_calls) == (4, 8)
    assert first.written_recurrent_bytes == first.recurrent_bytes
    per_row = first.recurrent_bytes // 4
    for offset in range(0, 32, 4):
        edit = ids.copy()
        edit[offset] = 66
        before = store.hybrid_info()
        out = verify(store, proc([[edit]], device=device))
        after = store.hybrid_info()
        assert out.usage.matched_tokens == (offset // 8 * 8,)
        assert after.replayed_tokens - before.replayed_tokens == offset % 8
        assert after.restored_recurrent_bytes - before.restored_recurrent_bytes == per_row * (offset >= 8)
        assert after.written_recurrent_bytes == after.recurrent_bytes
    # Issued matrices cannot alias either the tree or a separately issued row.
    for layer in original.cache.kv.layers:
        for tensor in layer.values():
            tensor.zero_()
    assert verify(store, source).usage.computed_tokens == 0


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("capacity", [1, 2, 3, 4])
def test_byte_exact_endpoint_admission_and_no_duplicate_cold_work(capacity, local, monkeypatch):
    model, proc = pair()
    source = proc([[[*range(32, 64)]]])
    attention, fixed, matrices = sizes(model, source)
    limit = attention + capacity * fixed
    store = cache(model, "budgeted", limit=4 * limit if local else limit,
                  max_namespace_bytes=limit if local else None, max_prefill_tokens=5)
    calls = []
    forward = model.prefill_suffix

    def observe(inputs, previous):
        calls.extend(inputs["input_ids"][0].tolist())
        return forward(inputs, previous)

    monkeypatch.setattr(model, "prefill_suffix", observe)
    first = verify(store, source)
    assert calls == list(range(32, 64))
    info = store.hybrid_info()
    assert info.checkpoints == capacity
    assert info.relaxed_rows == int(capacity < 4)
    assert info.unretained_rows == 0 and store.info().tensor_bytes == limit
    assert info.written_recurrent_bytes == capacity * matrices
    second = verify(store, source)
    assert second.usage.computed_tokens == 0 and calls == list(range(32, 64))
    assert store.hybrid_info().restored_recurrent_bytes == matrices
    torch.testing.assert_close(first.cache.kv.layers, second.cache.kv.layers, atol=0., rtol=0.)
    # Tenant-local pressure cannot consume another namespace's allowance.
    if local:
        assert verify(store, source, "b").usage.matched_tokens == (0,)
        assert store.info().tensor_bytes == limit * 2
        store.clear(namespace="a")
        assert verify(store, source, "b").usage.computed_tokens == 0


@pytest.mark.parametrize("policy", ["bounded", "budgeted"])
def test_too_little_space_keeps_a_valid_prefix_without_claiming_an_endpoint(policy):
    model, proc = pair()
    source = proc([[[*range(32, 64)]]])
    attention, fixed, matrices = sizes(model, source)
    limit = attention + fixed - 1
    store = cache(model, policy, limit=limit)
    verify(store, source)
    first = store.hybrid_info()
    assert first.unretained_rows == 1 and first.relaxed_rows == 0
    assert first.checkpoints == 1 and first.written_recurrent_bytes == matrices
    assert verify(store, source).usage.matched_tokens == (8,)
    assert store.hybrid_info().unretained_rows == 2
    assert store.info().tensor_bytes <= limit
    tiny = cache(model, policy, limit=1)
    verify(tiny, source)
    assert tiny.info().blocks == 0 and tiny.hybrid_info().written_recurrent_bytes == 0


def test_budget_subtracts_pinned_ancestor_and_allows_one_last_snapshot():
    model, proc = pair()
    ids = list(range(32, 64))
    whole = proc([[ids]])
    attention, fixed, _ = sizes(model, whole)
    store = cache(model, "budgeted", limit=attention + 2 * fixed)
    verify(store, proc([[ids[:8]]]))
    assert verify(store, whole).usage.matched_tokens == (8,)
    assert store.hybrid_info().relaxed_rows == 1
    assert store.info().tensor_bytes == attention + 2 * fixed
    assert verify(store, whole).usage.computed_tokens == 0
    store.clear()
    assert store.info().blocks == 0
    assert verify(store, whole).usage.matched_tokens == (0,)
    with torch.no_grad():
        model.embedding.weight[45].add_(.03)
    assert verify(store, whole).usage.matched_tokens == (0,)
    assert store.info().invalidations == 1


def test_zero_column_cost_with_recurrent_layers_only():
    model, proc = pair(recurrent_only=True)
    request = proc([[[*range(32, 64)]]])
    attention, fixed, _ = sizes(model, request)
    assert attention == 0
    store = cache(model, "budgeted", replay=0, limit=fixed * 2)
    verify(store, request)
    assert store.hybrid_info().checkpoints == 2
    assert verify(store, request).usage.computed_tokens == 0


@pytest.mark.parametrize("groups", ["clip", "group"])
@pytest.mark.parametrize("policy", ["bounded", "budgeted"])
def test_atomic_media_and_timestamp_changes_with_chunking(policy, groups):
    model, proc = pair()
    store = cache(model, policy, replay=3, max_prefill_tokens=4, max_feature_bytes=1 << 18,
                  video_granularity=groups)
    rng = torch.Generator().manual_seed(123)
    image = torch.rand(3, 16, 24, generator=rng)
    frames = torch.rand(5, 3, 16, 24, generator=rng)
    for i in (0, 1, 2, 0, 3):
        clip = frames.clone()
        if i == 1:
            clip[2].neg_()
        stamps = [[4], [8, 6] if i == 2 else [6], [7]]
        row = [[32, 33, 34, 35], image, [44, 47], Video(clip, stamps), [14, 18 + i]]
        before = store.hybrid_info()
        out = verify(store, proc([row]))
        if before.checkpoints:
            assert out.usage.matched_images == (1,)
        assert store.hybrid_info().replayed_tokens - before.replayed_tokens <= 3


@pytest.mark.parametrize("policy,value", [
    ("all", 0), ("adaptive", 2), ("terminal", 1), ("media", 3),
    ("bounded", None), ("budgeted", True), ("budgeted", -1), ("bounded", 0.0),
])
def test_new_options_never_silently_change_legacy_policies(policy, value):
    model, _ = pair()
    with pytest.raises(ValueError, match="max_replay_tokens"):
        cache(model, policy, replay=value)
