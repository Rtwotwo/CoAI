"""Validate retained hybrid video prompts against independent raw media histories.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher, QwenVLCacheGeometry
from coai.models.vision_language.qwen3_5_vl import Qwen3_5Config, Qwen3_5Processor, Video
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig, Qwen3_5MoeProcessor


FAMILIES = ("qwen3_5", "qwen3_5_moe")
TARGETS = [("cpu", torch.float32)]
if torch.cuda.is_available():
    TARGETS.extend([("cuda", torch.float32), ("cuda", torch.float16)])
    if torch.cuda.is_bf16_supported():
        TARGETS.append(("cuda", torch.bfloat16))


def _fixture(family, device="cpu", dtype=torch.float32, *, layers=None, kernel=4):
    config = AutoConfig.for_model(family)
    text = replace(config.text_config, layer_types=layers or config.text_config.layer_types,
                   linear_conv_kernel_dim=kernel)
    config = replace(config, text_config=text)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        model = AutoModelForImageTextToText.from_config(config).eval().to(device=device, dtype=dtype)
    proc = (Qwen3_5Processor if family == "qwen3_5" else Qwen3_5MoeProcessor)(config)
    generator = torch.Generator(device="cpu").manual_seed(317)
    image = torch.randn(3, 16, 24, generator=generator)
    clip = Video(torch.randn(5, 3, 16, 16, generator=generator), [[7], [8, 9], [10]])
    return model, proc, [[[0, 2, 3]], [[30], image, [32, 33]], [[34, 35], clip, [37], image, [41]]]


def _charge(engine, held):
    geometry = engine.geometry
    measured = {"key": 0, "value": 0, "memory": 0, "conv": 0}
    for state in held.caches:
        for layer in state.kv.layers:
            for name, value in layer.items():
                measured[name] += value.numel() * value.element_size()
                expected = torch.float32 if name == "memory" else engine.model.embedding.weight.dtype
                assert value.dtype == expected
    count = len(held.plan.lengths)
    assert measured["memory"] == count * geometry.memory_bytes_per_row
    assert measured["conv"] == count * geometry.conv_bytes_per_row
    assert held.recurrent_bytes == count * engine.bytes_per_row == held.plan.recurrent_bytes
    assert held.attention_bytes == measured["key"] + measured["value"]
    assert held.kv_bytes == geometry.payload_bytes(count, held.plan.padded_tokens + count * held.appended)
    assert held.kv_bytes == sum(measured.values())


def _compare(engine, batch, proc, rows):
    _charge(engine, batch)
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        for lane, row in enumerate(group.rows):
            expected, fresh = engine.model.prefill(**proc([rows[row]], device=engine.device))
            mask = cache.key_mask[lane]
            assert int(mask.sum()) == fresh.length
            assert cache.next_position[lane] == fresh.next_position[0]
            torch.testing.assert_close(batch.logits[row], expected[0], atol=3e-5, rtol=3e-5)
            for layer, oracle in zip(cache.kv.layers, fresh.kv.layers, strict=True):
                assert layer.keys() == oracle.keys()
                for name, value in layer.items():
                    actual = value[lane, :, mask] if name in ("key", "value") else value[lane]
                    torch.testing.assert_close(actual, oracle[name][0], atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device,dtype", TARGETS)
def test_hybrid_projection_pause_and_bitwise_migration(family, device, dtype):
    model, proc, rows = _fixture(family, device, dtype)
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20, max_batch_size=3)
    prepared = engine.prepare(rows, project=True, reserve_tokens=6)
    with model.model.visual.register_forward_pre_hook(lambda *_: pytest.fail("Repeated vision call")):
        batch = engine.prefill_prepared(prepared)
    _charge(engine, batch)
    assert batch.matched_tokens == (0, 0, 0)
    # Compare native grouping in the same precision before testing the
    # independent singleton oracle in FP32. Expert routing can be sensitive
    # to small backend differences near tied logits.
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        raw = proc([rows[i] for i in group.rows], device=device)
        scores, expected = model.prefill(**raw)
        assert torch.equal(batch.logits[list(group.rows)], scores)
        for observed, target in zip(cache.kv.layers, expected.kv.layers, strict=True):
            assert all(torch.equal(observed[k], v) for k, v in target.items())

    ids = torch.arange(42, 51, device=device).reshape(3, 3)
    visible = torch.tensor([[0, 0, 0], [1, 0, 1], [0, 1, 1]], device=device, dtype=torch.bool)
    _, paused = engine.decode(batch, ids, attention_mask=visible)
    _charge(engine, paused)
    assert torch.equal(paused.logits[0], batch.logits[0])
    assert torch.equal(paused.next_positions, batch.next_positions + visible.sum(1))
    order = (2, 0, 2, 1)
    transition = engine.plan_repack(paused, order)
    minimum = transition.minimum_overlap_kv_bytes
    assert minimum == paused.kv_bytes + engine.geometry.payload_bytes(4, sum(transition.destination.lengths))
    with pytest.raises(ValueError, match="overlap"):
        engine.repack(paused, order, max_overlap_kv_bytes=minimum - 1)
    fork = engine.repack(paused, order, max_overlap_kv_bytes=minimum, padding_side="right")
    assert fork.kv_bytes + paused.kv_bytes == minimum and fork.plan.reserve_tokens == 3
    _charge(engine, fork)
    sources = {i: (c, j) for g, c in zip(paused.plan.groups, paused.caches, strict=True)
               for j, i in enumerate(g.rows)}
    for group, cache in zip(fork.plan.groups, fork.caches, strict=True):
        for lane, i in enumerate(group.rows):
            source, src = sources[order[i]]
            for layer, original in zip(cache.kv.layers, source.kv.layers, strict=True):
                for key in original:
                    if key in ("memory", "conv"):
                        assert torch.equal(layer[key][lane], original[key][src])
                        assert layer[key].data_ptr() != original[key].data_ptr()
                    else:
                        assert torch.equal(layer[key][lane, :, cache.key_mask[lane]],
                                           original[key][src, :, source.key_mask[src]])
    tail = torch.arange(52, 60, device=device).reshape(4, 2)
    _, resumed = engine.decode(fork, tail)
    _charge(engine, resumed)
    assert torch.equal(resumed.next_positions, fork.next_positions + 2)
    if dtype == torch.float32:
        history = [[*rows[i], ids[i, visible[i]].tolist()] if i else rows[i] for i in range(3)]
        _compare(engine, paused, proc, history)
        _compare(engine, resumed, proc, [[*history[i], t] for i, t in zip(order, tail.tolist(), strict=True)])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("checkpoint", ["all", "adaptive", "media", "terminal"])
def test_shared_video_state_survives_retime_edit_and_namespace_clear(family, checkpoint):
    model, proc, rows = _fixture(family)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=4, hybrid_policy=checkpoint,
                                  max_feature_bytes=1 << 20, video_granularity="group",
                                  eviction_policy="lfu")
    engine = QwenVLBatcher(model, prefix_cache=store, max_kv_bytes=2 << 20)
    batch = engine.prefill(rows, namespace="source")
    _compare(engine, batch, proc, rows)
    warm = engine.prefill(rows, namespace="source", padding_side="right")
    assert warm.matched_tokens == batch.plan.lengths
    clip = rows[2][1]
    replacement = Video(clip.frames, [[7], [11], [10]])
    edited = [*rows[:2], [rows[2][0], replacement, *rows[2][2:]]]
    changed = engine.prefill(edited, namespace="source")
    assert changed.matched_tokens[:2] == warm.matched_tokens[:2]
    assert changed.matched_tokens[2] < changed.plan.lengths[2]
    assert not sum(u.projected_misses for u in changed.prefix_usage)
    _compare(engine, changed, proc, edited)
    store.clear()
    fork = engine.repack(warm, (2, 2, 0), reserve_tokens=2)
    assert not fork.prefix_usage
    _compare(engine, fork, proc, [rows[2], rows[2], rows[0]])


@pytest.mark.parametrize("kind", ["full_attention", "linear_attention"])
def test_one_state_kind_kernel_one_and_exact_capacity(kind):
    model, proc, rows = _fixture("qwen3_5", layers=(kind,) * 4, kernel=1)
    geometry = QwenVLCacheGeometry.from_config(model.config)
    assert not geometry.conv_bytes_per_row
    assert bool(geometry.bytes_per_token) == (kind == "full_attention")
    slots = sum(proc([row])["input_ids"].numel() for row in rows)
    budget = geometry.payload_bytes(3, slots + 6)
    with model.model.visual.register_forward_pre_hook(lambda *_: pytest.fail("Projection before admission")):
        with pytest.raises(ValueError, match="max_kv_bytes"):
            QwenVLBatcher(model, max_kv_bytes=budget - 1).prepare(rows, project=True, reserve_tokens=2)
    engine = QwenVLBatcher(model, max_kv_bytes=budget)
    batch = engine.prefill(rows, reserve_tokens=2)
    _compare(engine, batch, proc, rows)
    _, extended = engine.decode(batch, torch.tensor([[5, 6], [7, 8], [9, 10]]))
    assert extended.kv_bytes == budget
    _compare(engine, extended, proc, [[*row, tail] for row, tail in zip(rows, ([5, 6], [7, 8], [9, 10]))])


@pytest.mark.parametrize("size,shape", [
    ("0.8b", (6, 18, 12288, 18874368, 663552)),
    ("35b-a3b", (10, 30, 20480, 62914560, 1474560)),
    ("122b-a10b", (12, 36, 24576, 150994944, 2654208)),
    ("397b-a17b", (15, 45, 30720, 188743680, 3317760)),
])
def test_released_geometry_without_weight_allocation(size, shape):
    config = Qwen3_5Config.released() if size == "0.8b" else Qwen3_5MoeConfig.released(size)
    geometry = QwenVLCacheGeometry.from_config(config, torch.bfloat16)
    assert geometry == QwenVLCacheGeometry(*shape)
    with pytest.raises(ValueError):
        geometry.payload_bytes(2, 1)
    with pytest.raises(ValueError):
        QwenVLCacheGeometry.from_config(config, torch.int8)
