"""Check physical vision work at the native model boundary, independently of scheduling.

Fixture geometry and packing contracts:
https://github.com/Rtwotwo/CoAI/tree/main/src/coai/models/vision_language
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/image_processing_pixtral.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
"""

from dataclasses import fields
from typing import NamedTuple

import pytest
import torch

from coai.generation.decode_slots import _checked_planes
from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.paged_continuous import _prepare
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits, VisionWorkInfo


CUDA = torch.cuda.is_available() and not torch.version.hip
DEVICES = ["cpu", "cuda"] if CUDA else ["cpu"]
CAPS = ("max_vision_batch_bytes", "max_vision_batch_patches")
PIXTRAL = ("mistral3", "ministral3_vl")
MASKED = ("smolvlm", "idefics3")
QWEN = ("qwen2_5_vl", "qwen3_vl")
RGB_BYTES = 3 * 16 * 16 * 4
PATCHES = 4 * 4  # All tiny towers use 4x4 patches on a 16x16 base canvas.


def _fixture(family, device="cpu"):
    model, rows, _, _ = _prepare(family, 314, (384, 21), 4, 7, torch.device(device))
    return model, rows[0][0], rows[1][0]


def _engine(model, **options):
    limits = ContinuousLimits(2048 * kv_bytes_per_token(model), max_active=6, resident_bytes=0)
    defaults = dict(batch_vision=True, batch_shared_prefill=True, batch_suffix=True,
                    share_prefix_pages=True, direct_suffix=True, page_size=7,
                    decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged")
    return ContinuousBatcher(model, limits, **(defaults | options))


def _submit(engine, name, row, length=1):
    engine.submit(name, row, namespace="test", max_new_tokens=length, stop_token_ids=())


class _Call(NamedTuple):
    images: int
    input_bytes: int
    patches: int
    padding_bytes: int = 0
    padding_patches: int = 0


def _measure(family, pixels, metadata):
    """Inspect tensors before any model-internal cast, patch merge or feature selection."""
    size = pixels.numel() * pixels.element_size()
    if family in QWEN:
        assert metadata.device.type == "cpu" and metadata.shape[1] == 3
        assert pixels.shape == (int(metadata.prod(1).sum()), 96)  # Two RGB frames per patch.
        return _Call(len(metadata), size, len(pixels))

    if family in MASKED:
        assert pixels.ndim == 5 and len(pixels) == 1
        assert metadata.dtype == torch.bool and metadata.device == pixels.device
        assert metadata.shape == (1, pixels.size(1), 16, 16)
        size += metadata.numel() * metadata.element_size()
        pixels = pixels[0]
    count, channels, height, width = pixels.shape
    assert channels == 3
    patches = count * (height // 4) * (width // 4)
    if family in PIXTRAL:
        assert metadata.device.type == "cpu" and metadata.shape == (count, 2)
        sizes = metadata.tolist()
        assert (height, width) == tuple(map(max, zip(*sizes)))
        area = count * height * width - sum(h * w for h, w in sizes)
        return _Call(count, size, patches, area * channels * pixels.element_size(), area // 16)

    assert (height, width) == (16, 16)
    if family == "llava_next":
        assert metadata.device.type == "cpu" and metadata.shape[1] == 2
        count = len(metadata)  # Native pixels are flat crops, sizes are per source image.
    return _Call(count, size, patches)


def _observe(monkeypatch, model, *, fail_second=False):
    family = model.config.model_type
    if family in QWEN:
        owner, method = model.model.visual, "forward"
    else:
        owner = model
        method = "get_projected_image_features" if family == "llama4" else "get_image_features"
    native = getattr(owner, method)
    calls = []

    def capture(pixel_values, *args, **kwargs):
        metadata = args[0] if args else next((kwargs[k] for k in (
            "image_sizes", "grid_thw", "pixel_attention_mask") if k in kwargs), None)
        assert pixel_values.device == model.embedding.weight.device
        call = _measure(family, pixel_values, metadata)
        if fail_second and len(calls) == 1:
            raise MemoryError("second native call")
        result = native(pixel_values, *args, **kwargs)
        calls.append(call)
        return result

    monkeypatch.setattr(owner, method, capture)
    return calls


def _check_work(engine, calls):
    info = engine.vision_work_info()
    assert isinstance(info, VisionWorkInfo)
    assert all(type(getattr(info, field.name)) is int for field in fields(info))
    assert info == VisionWorkInfo(
        batches=len(calls), images=sum(c.images for c in calls),
        input_bytes=sum(c.input_bytes for c in calls), padding_bytes=sum(c.padding_bytes for c in calls),
        patches=sum(c.patches for c in calls), padding_patches=sum(c.padding_patches for c in calls),
        peak_input_bytes=max((c.input_bytes for c in calls), default=0),
        peak_patches=max((c.patches for c in calls), default=0),
        peak_images=max((c.images for c in calls), default=0),
    )
    cache = engine.vision_info()
    assert (cache.batches, cache.peak_batch_images) == (info.batches, info.peak_images)
    return info


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("cap", CAPS)
def test_exact_fit_and_one_short_at_native_boundary(family, cap, monkeypatch):
    model, _, square = _fixture(family)
    unit_bytes, patches = RGB_BYTES, PATCHES
    if family in MASKED:
        # A partly masked image still occupies its entire pixel and boolean canvases.
        square = square[:, :8]
        unit_bytes += 16 * 16
    elif family in QWEN:
        square = square.double()
        unit_bytes *= 4  # Temporal duplication and FP64 source for an FP32 tower.
    elif family == "llava_next":
        unit_bytes *= 3
        patches *= 3

    if family in ("internvl", "llama4"):
        # Two different detail tiles and a thumbnail from one image.
        row = [torch.cat((square, square.flip(-1)), -1), [44]]
    else:
        row = [square, [42], square.flip(-1), [43], square.flip(-2), [44]]

    cost = unit_bytes if cap == CAPS[0] else patches
    calls = _observe(monkeypatch, model)
    small = _engine(model, **{cap: cost - 1})
    with pytest.raises(BufferError, match=cap):
        _submit(small, "reject", row)
    assert small.idle and not small.info().waiting_bytes and not calls
    _check_work(small, [])

    engine = _engine(model, **{cap: 2 * cost})
    _submit(engine, "fit", row)
    assert not calls
    assert [event.request_id for event in engine.step()] == ["fit"]
    assert sorted(calls) == [_Call(n, n * unit_bytes, n * patches) for n in (1, 2)]
    _check_work(engine, calls)


def test_anyres_uses_actual_crops_without_queue_padding(monkeypatch):
    model, wide, _ = _fixture("llava_next")
    # The processor pads both images to five crops. Only 3 + 5 reach CLIP.
    row = [wide, [44], wide.repeat(1, 2, 1), [45]]
    engine = _engine(model, max_vision_batch_bytes=8 * RGB_BYTES, max_vision_batch_patches=8 * PATCHES)
    calls = _observe(monkeypatch, model)
    _submit(engine, "ragged", row)
    assert len(engine.step()) == 1
    assert calls == [_Call(2, 8 * RGB_BYTES, 8 * PATCHES)]
    _check_work(engine, calls)


def _check_kv(engine, name, expected):
    slot = engine._active[name].slot
    arena = engine._arena
    columns = [p * arena.page_size + i for p in arena._leases[slot.lease] for i in range(arena.page_size)]
    actual = arena._storage[:, columns[:slot.length]].transpose(1, 2).unsqueeze(1)
    torch.testing.assert_close(slot.cursor, expected.next_position)
    # Match the FP32 tolerances in tests/inference/test_vision_suffix.py.
    torch.testing.assert_close(actual, torch.stack(_checked_planes(expected, 1)), atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family,cap", list(zip(PIXTRAL, CAPS, strict=True)))
@torch.no_grad()
def test_pixtral_regroups_misses_and_restores_occurrences(family, cap, device, monkeypatch):
    model, wide, _ = _fixture(family, device)
    tall = wide.transpose(-1, -2).contiguous()
    # Every cross-orientation pair needs at least 2 * 24 * 24 pixels.
    # Only like orientations fit the two 16 * 32 slots, with 16 * 8 padding.
    row = [[41], wide, [42], tall, [43], wide[:, :, :24], [44], tall[:, :24], [45], wide.clone(), [46]]
    engine = _engine(model, **{cap: 4 * (RGB_BYTES if cap == CAPS[0] else PATCHES)})
    _submit(engine, "mixed", row, length=3)
    prompt, = encode_prompts(model.config, [row])
    logits, reference = model.prefill(**{k: v.to(device) for k, v in prompt.items()})
    calls = _observe(monkeypatch, model)
    for index in range(3):
        event, = engine.step()
        assert (event.request_id, event.index) == ("mixed", index)
        assert calls == [_Call(2, 4 * RGB_BYTES, 4 * PATCHES, RGB_BYTES // 2, PATCHES // 2)] * 2
        assert engine.vision_info().coalesced == 1
        _check_work(engine, calls)
        text = logits.reshape(-1).float().clone()
        text[list(model.config.media_ids)] = -torch.inf
        score, token = text.log_softmax(-1).max(-1)
        assert event.token_id == token.item()
        assert event.logprob == pytest.approx(score.item(), abs=3e-5, rel=0)
        if index < 2:
            _check_kv(engine, "mixed", reference)
            logits, reference = model.decode(token.reshape(1, 1), reference)
    assert engine.idle and not engine.info().active_kv_bytes


def test_dtype_buckets_keep_independent_byte_patch_and_image_peaks(monkeypatch):
    model, a, b = _fixture("qwen3_vl")
    engine = _engine(model, max_vision_batch_bytes=6 * RGB_BYTES, max_vision_batch_patches=2 * PATCHES,
                     max_vision_batch_images=2)
    calls = _observe(monkeypatch, model)
    for key, image in (("a", a), ("b", b), ("large", a.repeat(1, 1, 2)[:, :, :24].double())):
        _submit(engine, key, [image, [44]])
    assert [e.request_id for e in engine.step()] == ["a", "b", "large"]
    assert sorted(calls) == [_Call(1, 6 * RGB_BYTES, 24), _Call(2, 4 * RGB_BYTES, 32)]
    _check_work(engine, calls)


@pytest.mark.parametrize("cap", CAPS)
def test_cap_validation_and_disabled_stats(cap):
    model, _, _ = _fixture("llava")
    for value in (0, -1, True, 1.0, "3"):
        with pytest.raises(ValueError, match=cap):
            _engine(model, **{cap: value})
    with pytest.raises(ValueError, match="batch_vision"):
        _engine(model, batch_vision=False, **{cap: 1})
    disabled = _engine(model, batch_vision=False, **{cap: None})
    with pytest.raises(RuntimeError, match="batch_vision"):
        disabled.vision_work_info()


@pytest.mark.parametrize("cap", CAPS)
def test_rejected_registered_image_does_not_take_queue_ownership(cap, monkeypatch):
    model, wide, square = _fixture("mistral3")
    unit = RGB_BYTES if cap == CAPS[0] else PATCHES
    engine = _engine(model, max_prepared_image_bytes=1 << 20, reuse_image_spans=True,
                     share_queued_images=True, vision_cache_bytes=1 << 20, **{cap: 2 * unit - 1})
    a, b = [engine.prepare_image(image, namespace="test") for image in (square, wide)]

    # Seed a genuine projection hit from a less restrictive batcher. With a
    # fixed cap the oversized image could never have populated this cache.
    warm = _engine(model, vision_cache_bytes=1 << 20)
    _submit(warm, "seed", [wide, [42]])
    warm.step()
    assert warm.vision_info().images == 1
    monkeypatch.setattr(engine._arena.vision, "_store", warm._arena.vision._store)
    calls = _observe(monkeypatch, model)
    _submit(engine, "first", [a, [41]])

    def state():
        return (engine.info(), engine.page_info(), engine.prepared_image_info(),
                engine.queued_image_info(), engine.vision_info(), engine.vision_work_info())

    before = state()
    with pytest.raises(BufferError, match=cap):
        _submit(engine, "retry", [a, [42], b, [43], b])
    assert state() == before and not calls
    assert engine.release_image(b, namespace="test")
    assert not engine.queued_image_info().retired_images
    _submit(engine, "retry", [a, [44]])
    assert [e.request_id for e in engine.step()] == ["first", "retry"]
    assert not engine.queued_image_info().references
    assert calls == [_Call(1, RGB_BYTES, PATCHES)]
    _check_work(engine, calls)


def test_mid_group_failure_retries_all_misses_and_preserves_completed_work(monkeypatch):
    model, a, b = _fixture("qwen3_vl")
    engine = _engine(model, max_vision_batch_patches=PATCHES, vision_cache_bytes=1 << 20,
                     max_prepared_image_bytes=1 << 20, reuse_image_spans=True, share_queued_images=True)
    x, y = [engine.prepare_image(image, namespace="test") for image in (a, b)]
    prefix = [44] * 28
    _submit(engine, "parent", [prefix + [45]], length=5)
    engine.step()
    empty = _check_work(engine, [])
    with pytest.raises(AttributeError):
        empty.batches = 1
    _submit(engine, "left", [prefix + [46], x, [49], y])
    _submit(engine, "right", [prefix + [47], x, [50]])
    queued = engine.queued_image_info()
    assert queued.references == 3
    unit = _Call(1, 2 * RGB_BYTES, PATCHES)
    with monkeypatch.context() as patch:
        partial = _observe(patch, model, fail_second=True)
        with pytest.raises(AdmissionError) as failure:
            engine.step()
    assert isinstance(failure.value.__cause__, MemoryError)
    assert failure.value.request_ids == ("left", "right")
    assert [(e.request_id, e.index) for e in failure.value.events] == [("parent", 1)]
    assert partial == [unit]
    failed = _check_work(engine, partial)
    assert engine.queued_image_info() == queued and engine.info().waiting == 2
    assert not engine.vision_info().images and len(engine._arena._leases) == 1

    calls = _observe(monkeypatch, model)
    parent, left, right = engine.step()
    assert [(e.request_id, e.index) for e in (parent, left, right)] == [
        ("parent", 2), ("left", 0), ("right", 0),
    ]
    assert left.matched_tokens and right.matched_tokens
    assert calls == [unit, unit] and engine.vision_info().images == 2
    assert engine.vision_info().coalesced == 1
    assert not engine.queued_image_info().references and not engine.info().waiting_bytes
    completed = _check_work(engine, partial + calls)
    assert (empty.batches, failed.batches, completed.batches) == (0, 1, 3)

    _submit(engine, "hot", [[51], y, [52], x, [53], x])
    assert [e.request_id for e in engine.step()] == ["parent", "hot"]
    assert engine.vision_info().hits == 3 and calls == [unit, unit]
    assert engine.clear_namespace("test") == 1
    assert engine.idle and not engine.info().active_kv_bytes and not engine._arena._leases
    assert not engine.vision_info().tensor_bytes and not engine.prepared_image_info().tensor_bytes
    assert engine.vision_work_info() == completed
    engine.reset()
    assert _check_work(engine, []) == empty and completed.batches == 3
    _submit(engine, "cold", [a, [45], b])
    engine.step()
    assert calls == [unit] * 4
    _check_work(engine, calls[2:])


@pytest.mark.parametrize("bounded", [False, True])
def test_image_limit_still_binds_under_loose_or_absent_caps(bounded, monkeypatch):
    model, a, b = _fixture("llava")
    engine = _engine(model, max_vision_batch_images=1,
                     max_vision_batch_bytes=2 * RGB_BYTES if bounded else None,
                     max_vision_batch_patches=2 * PATCHES if bounded else None)
    calls = _observe(monkeypatch, model)
    row = [a, [43], b]
    _submit(engine, "row", row, length=3)
    engine.step()
    assert calls == [_Call(1, RGB_BYTES, PATCHES)] * 2
    work = _check_work(engine, calls)
    # A full KV hit skips both towers even without a projection cache.
    _submit(engine, "alias", row)
    _, alias = engine.step()
    assert alias.matched_tokens == alias.prompt_tokens
    assert len(calls) == 2 and engine.vision_work_info() == work


@pytest.mark.skipif(not CUDA or not torch.cuda.is_bf16_supported(), reason="requires BF16 CUDA")
def test_llama4_bf16_keeps_single_tile_precision_policy(monkeypatch):
    model, wide, _ = _fixture("llama4", "cuda")
    model.bfloat16()
    engine = _engine(model, max_vision_batch_bytes=3 * RGB_BYTES, max_vision_batch_patches=3 * PATCHES)
    calls = _observe(monkeypatch, model)
    _submit(engine, "tiles", [wide, [43]])
    engine.step()
    assert calls == [_Call(1, RGB_BYTES, PATCHES)] * 3
    _check_work(engine, calls)
