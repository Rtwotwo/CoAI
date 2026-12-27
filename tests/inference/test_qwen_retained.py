"""Retain native Qwen media under separate physical and rotary constraints.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.inference import (
    LlavaBatcher, PreparedBatch, QwenVLBatch, QwenVLBatcher, QwenVLPrepared, RetainedBatch,
)
from coai.models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video as TimedClip
from coai.models.vision_language.qwen3_vl import Video as StampedClip


FAMILIES = ("qwen2_5_vl", "qwen3_vl")
DEVICES = [("cpu", torch.float32)]
if torch.cuda.is_available():
    DEVICES += [("cuda", torch.float32), ("cuda", torch.float16)]
    if torch.cuda.is_bf16_supported():
        DEVICES.append(("cuda", torch.bfloat16))


def _fixture(family, device="cpu", dtype=torch.float32):
    torch.manual_seed(711)
    config = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device=device, dtype=dtype)
    # Isolate scheduling from backend rounding. FP32 also crosses backends.
    # The BF16 eager/SDPA discrepancy is measured separately below.
    backend = "eager" if dtype == torch.float32 else config.attention_backend
    oracle = AutoModelForImageTextToText.from_config(replace(config, attention_backend=backend))
    oracle.load_state_dict(model.state_dict(), strict=True)
    oracle.eval().to(device=device, dtype=dtype)
    frames = torch.randn(5, 3, 16, 24)
    image = torch.randn(3, 24, 40)
    pack = (Qwen2_5_VLProcessor if family == "qwen2_5_vl" else Qwen3VLProcessor)(config)

    def requests(edit=None):
        pixels = frames.clone()
        if edit == "frame":
            pixels[2].neg_()
        stamps = [[9, 7], [10, 12, 13] if edit == "clock" else [10], [11, 8]]
        clip = (TimedClip(pixels, seconds_per_grid_ts=0.5 if edit == "clock" else 2.)
                if family == "qwen2_5_vl" else StampedClip(pixels, timestamps=stamps))
        return [[[2], image.clone(), [6, 3]], [[7, 4], clip, [3]], [[2, 8, 1]], [[0], image.clone(), [1]]]

    @torch.no_grad()
    def reference(rows):
        return [oracle.prefill(**pack([row], device=device)) for row in rows]

    return model, requests, reference


def _close(x, y):
    tol = {torch.float32: 3e-5, torch.float16: 5e-3, torch.bfloat16: 2e-2}[x.dtype]
    torch.testing.assert_close(x, y, rtol=tol, atol=tol)


def _check(batch, expected):
    assert isinstance(batch, QwenVLBatch) and isinstance(batch, RetainedBatch)
    assert batch.next_positions.tolist() == [int(kv.next_position[0]) for _, kv in expected]
    assert batch.visible_lengths.tolist() == [kv.length for _, kv in expected]
    assert batch.kv_bytes == sum(c.kv.nbytes for c in batch.caches)
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        for lane, idx in enumerate(group.rows):
            scores, gold = expected[idx]
            _close(batch.logits[idx], scores[0])
            visible = cache.key_mask[lane]
            for layer, target in zip(cache.kv.layers, gold.kv.layers, strict=True):
                for name in ("key", "value"):
                    _close(layer[name][lane, :, visible], target[name][0])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device,dtype", DEVICES)
def test_projection_reuse_holes_and_branch_cursors(family, device, dtype):
    model, requests, reference = _fixture(family, device, dtype)
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20, max_batch_size=2)
    rows = requests()
    gold = reference(rows)
    prepared = engine.prepare(rows, reserve_tokens=7, project=True)
    assert isinstance(prepared, QwenVLPrepared) and isinstance(prepared, PreparedBatch)
    assert prepared.padding_side == "left"
    visits = []
    with model.model.visual.register_forward_pre_hook(lambda *args: visits.append(1)):
        batch = engine.prefill_prepared(prepared)
        _check(batch, gold)
        _check(engine.prefill_prepared(prepared), gold)
        assert not visits
    assert batch.matched_video_groups == ()
    reserved = torch.tensor(model.config.media_ids, dtype=torch.long, device=device)
    assert not torch.isin(batch.greedy(), reserved).any()
    assert batch.next_positions[1] != batch.visible_lengths[1]
    assert batch.next_positions[0] != batch.visible_lengths[0]
    _check(engine.prefill(rows, padding_side="right"), gold)

    ids = torch.tensor([[2, 9, 5], [4, 7, 8], [12, 4, 2], [3, 6, 1]], device=device)
    mask = torch.tensor([[1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 1, 0]], dtype=torch.bool, device=device)
    _, parent = engine.decode(batch, ids, attention_mask=mask)
    histories = [row + [t[v].tolist()] if v.any() else row for row, t, v in zip(rows, ids, mask)]
    old = reference(histories)
    _check(parent, old)
    assert torch.equal(parent.next_positions, batch.next_positions + mask.sum(1))
    selection = [2, 1, 1, 0]
    preview = engine.plan_repack(parent, selection)
    branch = engine.repack(parent, selection, max_overlap_kv_bytes=preview.minimum_overlap_kv_bytes,
                           padding_side="right")
    assert branch.plan.reserve_tokens == 4
    assert branch.kv_bytes + parent.kv_bytes == preview.minimum_overlap_kv_bytes
    _check(branch, [old[i] for i in selection])
    # Repacking a visible plane does no arithmetic, even in reduced precision.
    parent_rows = {row: (cache, lane) for group, cache in zip(parent.plan.groups, parent.caches)
                   for lane, row in enumerate(group.rows)}
    for group, cache in zip(branch.plan.groups, branch.caches, strict=True):
        for lane, row in enumerate(group.rows):
            source, index = parent_rows[selection[row]]
            for original, copied in zip(source.kv.layers, cache.kv.layers, strict=True):
                for key in ("key", "value"):
                    assert torch.equal(original[key][index, :, source.key_mask[index]],
                                       copied[key][lane, :, cache.key_mask[lane]])
    tail = torch.tensor([[21, 22], [23, 24], [25, 26], [27, 28]], device=device)
    _, updated = engine.decode(branch, tail)
    _check(updated, reference([histories[j] + [tail[i].tolist()] for i, j in enumerate(selection)]))
    _check(parent, old)


@pytest.mark.parametrize("family", FAMILIES)
def test_clock_change_frame_replacement_and_namespace(family):
    model, requests, reference = _fixture(family)
    store = MultimodalPrefixCache(
        model, max_bytes=2**20, block_size=2, max_feature_bytes=2**20,
        video_granularity="group" if family == "qwen3_vl" else "clip", coalesce_kv=True,
    )
    engine = QwenVLBatcher(model, prefix_cache=store, max_kv_bytes=2**21, max_batch_size=2)
    cold = engine.prefill(requests(), namespace="a")
    _check(cold, reference(requests()))
    assert cold.matched_tokens == (0,) * 4
    for edit in ("clock", "frame"):
        rows = requests(edit)
        changed = engine.prefill(rows, padding_side="right", namespace="a")
        _check(changed, reference(rows))
        assert all(changed.matched_tokens[i] == changed.plan.lengths[i] for i in (0, 2, 3))
        assert 0 < changed.matched_tokens[1] < changed.plan.lengths[1]
        misses = sum(u.projected_misses for u in changed.prefix_usage)
        assert misses == int(edit == "frame")
        if family == "qwen3_vl":
            assert changed.matched_video_groups == (0, 1, 0, 0)
        else:
            assert changed.matched_video_groups == ()
            if edit == "clock":
                assert changed.plan.lengths == cold.plan.lengths
                assert changed.next_positions[1] != cold.next_positions[1]
        fork = engine.repack(changed, [1, 1, 0])
        assert fork.matched_video_groups == ()
        _check(fork, [reference([rows[i]])[0] for i in (1, 1, 0)])
    original = engine.prefill(requests(), namespace="a", policy="individual")
    assert original.matched_tokens == cold.plan.lengths
    _check(original, reference(requests()))
    assert engine.prefill(requests(), namespace="b").matched_tokens == (0,) * 4
    with pytest.raises(ValueError, match="namespace"):
        engine.prefill(requests())
    with pytest.raises(ValueError, match="raw"):
        engine.prepare(requests(), project=True)


def test_absolute_time_limit_is_checked_before_any_tower_or_cache_update():
    config = AutoConfig.for_model("qwen2_5_vl")
    config = replace(config, text_config=replace(config.text_config, max_position_embeddings=64))
    model = AutoModelForImageTextToText.from_config(config).eval()
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    frames = torch.randn(5, 3, 16, 16)
    short = [[1, 2]]
    timed = [[2], TimedClip(frames, seconds_per_grid_ts=7.), [3]]
    huge = [[2], TimedClip(frames, seconds_per_grid_ts=100.), [3]]
    visits = []
    with model.model.visual.register_forward_pre_hook(lambda *a: visits.append(1)):
        with pytest.raises(ValueError, match="rotary context"):
            engine.prepare([timed, huge], project=True, policy="individual")
        with pytest.raises(ValueError, match="rotary context"):
            engine.prepare([timed], project=True, reserve_tokens=4)
    assert not visits
    batch = engine.prefill([short, timed], policy="individual", reserve_tokens=3)
    assert batch.next_positions.tolist() == [2, 61]
    assert max(batch.plan.lengths) < 61
    with model.model.language_model.register_forward_pre_hook(lambda *a: visits.append(1)):
        with pytest.raises(ValueError, match="rotary context"):
            engine.decode(batch, torch.ones(2, 4, dtype=torch.long))
        with pytest.raises(ValueError, match="rotary context"):
            engine.plan_repack(batch, [1, 1], reserve_tokens=4)
        with pytest.raises(ValueError, match="rotary context"):
            engine.repack(batch, [1], reserve_tokens=4)
        assert engine.repack(batch, [0], reserve_tokens=10).plan.reserve_tokens == 10
    assert not visits
    valid = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.bool)
    _, end = engine.decode(batch, torch.ones_like(valid, dtype=torch.long), attention_mask=valid)
    assert end.next_positions.tolist() == [6, 64]
    with pytest.raises(ValueError, match="rotary context"):
        engine.decode(end, end.greedy())
    _, paused = engine.decode(end, end.greedy(), attention_mask=torch.tensor([[True], [False]]))
    assert paused.next_positions.tolist() == [7, 64]


@pytest.mark.parametrize("family", FAMILIES)
def test_snapshot_admission_isolation_and_invalidations(family):
    model, requests, reference = _fixture(family)
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    rows = requests()
    gold = reference(rows)
    stored = engine.prepare(rows)
    assert stored.padding_side == "left"
    rows[0][1].zero_()
    rows[1][1].frames.neg_()
    rows[1][0].append(9)
    batch = engine.prefill_prepared(stored)
    _check(batch, gold)
    visits = []
    with model.model.visual.register_forward_pre_hook(lambda *args: visits.append(1)):
        with pytest.raises(ValueError, match="max_kv_bytes"):
            QwenVLBatcher(model, max_kv_bytes=1).prepare(requests(), project=True)
    assert not visits
    other = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    with pytest.raises(ValueError, match="another"):
        other.prefill_prepared(stored)
    with pytest.raises(ValueError, match="another"):
        other.repack(batch)
    with pytest.raises(ValueError, match="namespace"):
        engine.prefill_prepared(stored, namespace="not-configured")
    for symbol in model.config.media_ids:
        with pytest.raises(ValueError, match="text"):
            engine.decode(batch, torch.full((4, 1), symbol, dtype=torch.long))
    with torch.no_grad():
        next(model.model.visual.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="changed"):
        engine.decode(batch, batch.greedy())
    with pytest.raises(ValueError, match="changed"):
        engine.prefill_prepared(stored)


def test_only_native_full_history_generation_models():
    llava = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llava")).eval()
    with pytest.raises(TypeError, match="Qwen"):
        QwenVLBatcher(llava, max_kv_bytes=65536)
    cfg = AutoConfig.for_model("qwen2_5_vl")
    text = replace(cfg.text_config, use_sliding_window=True, sliding_window=8, max_window_layers=0,
                   layer_types=("sliding_attention",) * cfg.text_config.num_hidden_layers)
    model = AutoModelForImageTextToText.from_config(replace(cfg, text_config=text)).eval()
    with pytest.raises(ValueError, match="full-history"):
        QwenVLBatcher(model, max_kv_bytes=65536)
    with pytest.raises(TypeError, match="LLaVA"):
        LlavaBatcher(model, max_kv_bytes=65536)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="Needs native BF16 CUDA inference")
def test_bfloat16_backend_difference_is_independent_of_the_batcher():
    model, requests, _ = _fixture("qwen3_vl", "cuda", torch.bfloat16)
    config = replace(model.config, attention_backend="eager")
    eager = AutoModelForImageTextToText.from_config(config).eval().to("cuda", dtype=torch.bfloat16)
    eager.load_state_dict(model.state_dict(), strict=True)
    rows = requests()
    processor = Qwen3VLProcessor(config)
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20, max_batch_size=2)
    held = engine.prefill_prepared(engine.prepare(rows, project=True))
    for group, cache in zip(held.plan.groups, held.caches, strict=True):
        raw = processor([rows[i] for i in group.rows], device="cuda")
        scores, baseline = model.prefill(**raw)
        other, direct = eager.prefill(**raw)
        _close(scores, other)
        assert torch.equal(scores, held.logits[list(group.rows)])
        for expected, actual, ref in zip(baseline.kv.layers, cache.kv.layers, direct.kv.layers, strict=True):
            for name in ("key", "value"):
                assert torch.equal(actual[name], expected[name])
                delta = (expected[name].float() - ref[name].float()).abs()
                assert torch.isfinite(delta).all()
                # Bound the global difference independently of local outliers.
                assert delta.square().mean().sqrt() < 0.01
