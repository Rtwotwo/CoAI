"""Observe LLaVA-NeXT scheduling at the real CLIP projection boundary.

The overview precedes the row-major detail grid. Only real views count.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/image_processing_llava_next.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
"""

from dataclasses import FrozenInstanceError, fields

import pytest
import torch

from coai.generation.decode_slots import _checked_planes
from coai.generation.prefill_inputs import encode_prompts, kv_bytes_per_token
from coai.harness.paged_continuous import _prepare
from coai.harness.prefix_planning import TransferProbe
from coai.inference import AdmissionError, AnyResWorkInfo, ContinuousBatcher, ContinuousLimits, VisionWorkInfo
from coai.models.vision_language.llava_next import LlavaNextProcessor


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() and not torch.version.hip else ["cpu"]
TILE_BYTES = 3 * 16 * 16 * 4
PATCHES = 4 * 4
REGISTERED = dict(max_prepared_image_bytes=1 << 20, reuse_image_spans=True, share_queued_images=True)


def _fixture(device="cpu", family="llava_next"):
    model, rows, _, _ = _prepare(family, 314, (128, 21), 4, 7, torch.device(device))
    wide, square = rows[0][0], rows[1][0]
    # Four distinct detail tiles with nonzero vertical unpadding in the merged raster.
    grid = torch.cat((wide, wide.flip(-1)), dim=1)[:, :26]
    return model, wide, grid, square


def _engine(model, **options):
    unit = kv_bytes_per_token(model)
    limits = ContinuousLimits(2048 * unit, resident_bytes=1024 * unit)
    defaults = dict(share_prefix_pages=True, page_size=7, batch_shared_prefill=True,
                    direct_suffix=True, batch_suffix=True, batch_vision=True,
                    decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged")
    return ContinuousBatcher(model, limits, **(defaults | options))


def _submit(engine, name, row, *, namespace="demo", length=1):
    engine.submit(name, row, namespace=namespace, max_new_tokens=length, stop_token_ids=())


def _tiles(model, *images):
    # Process singletons independently so no padded slot can enter the expectation.
    processor = LlavaNextProcessor(model.config)
    return torch.cat([processor.preprocess(image) for image in images])


def _observe(monkeypatch, model, *, fail_on=None):
    project = model.model.project_tiles
    calls = []

    def capture(pixels):
        assert pixels.device == model.embedding.weight.device
        assert pixels.shape[1:] == (3, 16, 16)
        calls.append(pixels.detach().cpu().clone())
        if len(calls) == fail_on:
            raise MemoryError("injected CLIP failure")
        return project(pixels)

    monkeypatch.setattr(model.model, "project_tiles", capture)
    return calls


def _check_work(engine, calls, *, images, peak_images, split):
    """Account from successful native inputs and independently specified image boundaries."""
    sizes = [batch.nbytes for batch in calls]
    tiles = sum(map(len, calls))
    peak = max(map(len, calls), default=0)
    work = engine.vision_work_info()
    assert work == VisionWorkInfo(
        batches=len(calls), images=images, input_bytes=sum(sizes), patches=tiles * PATCHES,
        peak_input_bytes=max(sizes, default=0), peak_patches=peak * PATCHES, peak_images=peak_images,
    )
    cache = engine.vision_info()
    assert (cache.batches, cache.peak_batch_images) == (len(calls), peak_images)
    info = engine.anyres_work_info()
    assert info == AnyResWorkInfo(tiles=tiles, peak_tiles=peak, split_images=split)
    assert all(type(getattr(info, field.name)) is int for field in fields(info))


def _prefills(model, rows):
    """Run ordinary unrestricted CLIP and the native full-image merge before installing the spy."""
    prompts = encode_prompts(model.config, list(rows.values()))
    device = model.embedding.weight.device
    return [model.prefill(**{k: v.to(device) for k, v in prompt.items()}) for prompt in prompts]


def _check_kv(engine, name, cache):
    slot = engine._active[name].slot
    arena = engine._arena
    pages = arena._leases[slot.lease]
    columns = [page * arena.page_size + i for page in pages for i in range(arena.page_size)]
    actual = arena._storage[:, columns[:slot.length]].transpose(1, 2).unsqueeze(1)
    torch.testing.assert_close(slot.cursor, cache.next_position, atol=0, rtol=0)
    torch.testing.assert_close(actual, torch.stack(_checked_planes(cache, 1)), atol=3e-5, rtol=3e-5)


def _check_generation(engine, rows, reference, matched):
    with TransferProbe() as probe:
        for name, row in rows.items():
            _submit(engine, name, row, length=3)
    assert not any(probe.report().values())
    for index in range(3):
        events = engine.step()
        assert [(e.request_id, e.index) for e in events] == [(name, index) for name in rows]
        for i, event in enumerate(events):
            logits, cache = reference[i]
            assert event.prompt_tokens + index == cache.kv.length
            assert event.matched_tokens == matched[i]
            scores = logits.reshape(-1).float().clone()
            scores[list(engine.model.config.media_ids)] = -torch.inf
            score, token = scores.log_softmax(-1).max(-1)
            assert event.token_id == token.item()
            assert event.logprob == pytest.approx(score.item(), abs=3e-5, rel=0)
            if index < 2:
                _check_kv(engine, event.request_id, cache)
                reference[i] = engine.model.decode(token.reshape(1, 1), cache)
    assert engine.idle and not engine.info().active_kv_bytes


@pytest.mark.parametrize("device", DEVICES)
def test_ragged_rows_and_warm_edits_match_full_native_prefill_and_decode(device, monkeypatch):
    model, wide, grid, square = _fixture(device)
    tall = wide.transpose(-1, -2)[:, :, :11].contiguous()
    left, right = [41] * 14, [42] * 21
    # Keep a full text block after each leading image so the edit cannot invalidate its last page.
    cold = {"left": [left, wide, [51] * 7 + [50], grid, [52]],
            "right": [right, tall, [53] * 7 + [50], square, [54], wide.clone(), [55]]}
    edits = {"edit-left": [left, wide, [51] * 7 + [61], square, [62], tall, [63], square.clone(), [64]],
             "edit-right": [right, tall, [53] * 7 + [65], grid, [66], wide, [67]]}
    prefixes = encode_prompts(model.config, [[left, wide], [right, tall]])
    matched = [p["input_ids"].numel() for p in prefixes]
    native, edited = _prefills(model, cold), _prefills(model, edits)
    engine = _engine(model, max_vision_batch_tiles=5, vision_cache_bytes=1 << 20)
    calls = _observe(monkeypatch, model)

    def unexpected(*args, **kwargs):
        pytest.fail("Setting only the tile cap must force CPU prefix planning")

    monkeypatch.setattr(model, "plan_prefix", unexpected)
    _check_generation(engine, cold, native, [0, 0])
    # 3 + 5 + 3 + 3 actual views. The second call crosses the request boundary.
    expected = _tiles(model, wide, grid, tall, square).split((5, 5, 4))
    torch.testing.assert_close(calls, list(expected), atol=0, rtol=0)
    _check_work(engine, calls, images=4, peak_images=2, split=2)
    info = engine.vision_info()
    assert (info.images, info.misses, info.coalesced, info.hits) == (4, 4, 1, 0)

    _check_generation(engine, edits, edited, matched)
    assert (engine.page_info().suffix_batches, engine.page_info().suffix_rows) == (1, 2)
    assert engine.vision_info().hits == 5
    assert len(calls) == 3
    _check_work(engine, calls, images=4, peak_images=2, split=2)


@pytest.mark.parametrize("tiles,images,byte_cap,patch_cap,widths,peak,split", [
    (1, 8, None, None, [1] * 11, 1, 3),
    (4, 1, None, None, [3, 4, 1, 3], 1, 1),
    (10, 2, None, None, [8, 3], 2, 0),
    (10, 3, None, None, [10, 1], 3, 1),
    (9, 8, 3 * TILE_BYTES - 1, 3 * PATCHES, [2, 2, 2, 2, 2, 1], 2, 3),
    (9, 8, 4 * TILE_BYTES, 4 * PATCHES - 1, [3, 3, 3, 2], 2, 2),
])
def test_greedy_native_cuts_respect_all_limits(tiles, images, byte_cap, patch_cap, widths, peak, split,
                                              monkeypatch):
    model, a, b, c = _fixture()
    engine = _engine(model, max_vision_batch_tiles=tiles, max_vision_batch_images=images,
                     max_vision_batch_bytes=byte_cap, max_vision_batch_patches=patch_cap)
    calls = _observe(monkeypatch, model)
    _submit(engine, "row", [a, [41], b, [42], c, [43]])
    assert not calls
    assert [e.request_id for e in engine.step()] == ["row"]
    torch.testing.assert_close(calls, list(_tiles(model, a, b, c).split(widths)), atol=0, rtol=0)
    _check_work(engine, calls, images=3, peak_images=peak, split=split)


def test_packed_edits_bucket_interleaved_dtypes_and_restore_row_order(monkeypatch):
    model, wide, grid, square = _fixture()
    engine = _engine(model, max_vision_batch_tiles=6, max_vision_batch_bytes=6 * TILE_BYTES,
                     max_vision_batch_patches=5 * PATCHES)
    # The cold collator separates dtypes. Independent suffixes can share one projection batch.
    prefix = [44] * 28
    _submit(engine, "parent", [prefix + [45]])
    engine.step()
    images = [wide.double(), square, grid.double(), wide.transpose(-1, -2).contiguous()]
    rows = {str(i): [prefix + [50 + i], image, [61]] for i, image in enumerate(images)}
    native = _prefills(model, rows)
    calls = _observe(monkeypatch, model)
    _check_generation(engine, rows, native, [len(prefix)] * len(rows))
    assert (engine.page_info().suffix_batches, engine.page_info().suffix_rows) == (1, 4)
    # Bytes bind FP64 at three views, patches bind FP32 at five.
    expected = [*_tiles(model, *images[::2]).split(3), *_tiles(model, *images[1::2]).split(5)]
    torch.testing.assert_close(calls, expected, atol=0, rtol=0)
    _check_work(engine, calls, images=4, peak_images=2, split=2)


@pytest.mark.parametrize("cap,unit", [
    ("max_vision_batch_bytes", 2 * TILE_BYTES),
    ("max_vision_batch_patches", PATCHES),
])
@pytest.mark.parametrize("registered", [False, True])
def test_one_tile_must_fit_at_submit_even_for_cached_or_registered_images(cap, unit, registered, monkeypatch):
    model, wide, _, _ = _fixture()
    image = wide.double()
    # Seed a real cache hit under a looser limit. Admission must still allow for eviction.
    seed = _engine(model, max_vision_batch_tiles=3, vision_cache_bytes=1 << 20)
    _submit(seed, "seed", [image, [41]])
    seed.step()
    assert seed.vision_info().images == 1
    engine = _engine(model, max_vision_batch_tiles=3, vision_cache_bytes=1 << 20,
                     **REGISTERED, **{cap: unit - 1})
    monkeypatch.setattr(engine._arena.vision, "_store", seed._arena.vision._store)
    calls = _observe(monkeypatch, model)
    source = engine.prepare_image(image, namespace="demo") if registered else image

    def state():
        return (engine.info(), engine.page_info(), engine.queued_image_info(), engine.prepared_image_info(),
                engine.vision_info(), engine.vision_work_info(), engine.anyres_work_info())

    before = state()
    with pytest.raises(BufferError, match=cap):
        _submit(engine, "retry", [source, [42], source])
    assert state() == before and engine.idle and not calls
    if registered:
        assert engine.release_image(source, namespace="demo")
        assert not engine.queued_image_info().retired_images
    _submit(engine, "retry", [[43]])
    assert [e.request_id for e in engine.step()] == ["retry"]
    assert not calls
    _check_work(engine, [], images=0, peak_images=0, split=0)

    exact = _engine(model, max_vision_batch_tiles=3, **{cap: unit})
    _submit(exact, "fits", [image, [44]])
    assert len(exact.step()) == 1
    torch.testing.assert_close(calls, list(_tiles(model, image).split(1)), atol=0, rtol=0)
    _check_work(exact, calls, images=1, peak_images=1, split=1)


@pytest.mark.parametrize("fail_on", [2, 3])
def test_failed_call_preserves_only_successful_work_and_retries_every_miss(fail_on, monkeypatch):
    model, a, b, _ = _fixture()
    engine = _engine(model, max_vision_batch_tiles=2, vision_cache_bytes=1 << 20, **REGISTERED)
    x, y = [engine.prepare_image(image, namespace="demo") for image in (a, b)]
    _submit(engine, "live", [[43] * 14], length=3)
    engine.step()
    _submit(engine, "one", [[44], x, [45], y])
    _submit(engine, "two", [[46], x, [47]])
    assert engine.release_image(x, namespace="demo")
    queued = engine.queued_image_info()
    assert queued.references == 3 and queued.retired_images == 1

    calls = _observe(monkeypatch, model, fail_on=fail_on)
    expected = list(_tiles(model, a, b).split(2))
    with pytest.raises(AdmissionError) as error:
        engine.step()
    assert isinstance(error.value.__cause__, MemoryError)
    assert error.value.request_ids == ("one", "two")
    assert [(e.request_id, e.index) for e in error.value.events] == [("live", 1)]
    torch.testing.assert_close(calls, expected[:fail_on], atol=0, rtol=0)
    # Call one starts A. Call two completes A and starts B. Neither may be published.
    completed = int(fail_on == 3)
    successful = calls[:-1]
    _check_work(engine, successful, images=completed, peak_images=1 + completed, split=completed)
    assert engine.queued_image_info() == queued and engine.info().waiting == 2
    assert not engine.vision_info().images and not engine.vision_info().tensor_bytes
    assert len(engine._arena._leases) == 1

    assert [(e.request_id, e.index) for e in engine.step()] == [("live", 2), ("one", 0), ("two", 0)]
    torch.testing.assert_close(calls[fail_on:], expected, atol=0, rtol=0)
    _check_work(engine, successful + calls[fail_on:], images=completed + 2,
                peak_images=2, split=completed + 2)
    info = engine.vision_info()
    assert (info.images, info.hits, info.misses, info.coalesced) == (2, 0, 2, 1)
    assert engine.idle and not engine.info().waiting_bytes
    assert not engine.queued_image_info().references and not engine.queued_image_info().retired_images


def test_namespace_isolation_clear_and_immutable_work_snapshots(monkeypatch):
    model, wide, _, _ = _fixture()
    engine = _engine(model, max_vision_batch_tiles=2, vision_cache_bytes=1 << 20)
    empty = engine.anyres_work_info()
    assert tuple(f.name for f in fields(empty)) == ("tiles", "peak_tiles", "split_images")
    with pytest.raises(FrozenInstanceError):
        empty.tiles = 1
    calls = _observe(monkeypatch, model)
    for tenant in ("left", "right"):
        _submit(engine, tenant, [wide, [41]], namespace=tenant)
    assert [e.request_id for e in engine.step()] == ["left"]
    assert [e.request_id for e in engine.step()] == ["right"]
    assert engine.vision_info().images == 2
    snapshot = engine.anyres_work_info()
    assert snapshot == AnyResWorkInfo(tiles=6, peak_tiles=2, split_images=2)
    engine.clear_namespace("left")
    assert engine.vision_info().images == 1 and engine.anyres_work_info() == snapshot
    for tenant, count in (("right", 4), ("left", 6)):
        _submit(engine, tenant, [[42], wide.clone(), [43]], namespace=tenant)
        event, = engine.step()
        assert event.request_id == tenant and not event.matched_tokens
        assert len(calls) == count
    assert (engine.vision_info().hits, engine.vision_info().misses) == (1, 3)
    torch.testing.assert_close(calls, list(_tiles(model, wide).split(2)) * 3, atol=0, rtol=0)
    _check_work(engine, calls, images=3, peak_images=1, split=3)
    engine.reset()
    assert empty == engine.anyres_work_info() == AnyResWorkInfo()
    assert engine.vision_work_info() == VisionWorkInfo() and not engine.vision_info().images
    assert snapshot.tiles == 6
    _submit(engine, "after-reset", [wide, [41]])
    engine.step()
    torch.testing.assert_close(calls[6:], list(_tiles(model, wide).split(2)), atol=0, rtol=0)
    _check_work(engine, calls[6:], images=1, peak_images=1, split=1)


@pytest.mark.parametrize("cap,unit", [
    ("max_vision_batch_bytes", TILE_BYTES),
    ("max_vision_batch_patches", PATCHES),
])
def test_default_still_rejects_or_schedules_whole_images(cap, unit, monkeypatch):
    model, wide, grid, _ = _fixture()
    calls = _observe(monkeypatch, model)
    small = _engine(model, **{cap: 5 * unit - 1})
    with pytest.raises(BufferError, match=cap):
        _submit(small, "large", [grid, [41]])
    assert small.idle and not calls
    engine = _engine(model, max_vision_batch_tiles=None, **{cap: 5 * unit})
    _submit(engine, "ragged", [wide, [41], grid, [42]])
    engine.step()
    torch.testing.assert_close(calls, [_tiles(model, wide), _tiles(model, grid)], atol=0, rtol=0)
    assert engine.vision_work_info().images == 2
    with pytest.raises(RuntimeError, match="max_vision_batch_tiles"):
        engine.anyres_work_info()


def test_tile_limit_requires_positive_exact_int_and_vision_batching():
    class IntSubclass(int):
        pass

    model, _, _, _ = _fixture()
    for value in (0, -1, True, False, 1.0, "2", IntSubclass(3)):
        with pytest.raises(ValueError, match="max_vision_batch_tiles"):
            _engine(model, max_vision_batch_tiles=value)
    with pytest.raises(ValueError, match="batch_vision"):
        _engine(model, batch_vision=False, max_vision_batch_tiles=2)
    with pytest.raises(RuntimeError, match="max_vision_batch_tiles"):
        _engine(model, batch_vision=False).anyres_work_info()


@pytest.mark.parametrize("family", ["llava", "llama4", "qwen3_vl"])
def test_other_vision_families_cannot_opt_in(family):
    model, _, _, _ = _fixture(family=family)
    with pytest.raises(ValueError, match="llava_next"):
        _engine(model, max_vision_batch_tiles=2)


def test_native_projection_and_cpu_planner_are_required(monkeypatch):
    model, _, _, _ = _fixture()
    with monkeypatch.context() as patch:
        patch.setattr(model.model, "project_tiles", None)
        with pytest.raises(TypeError, match="project_tiles"):
            _engine(model, max_vision_batch_tiles=2)
    monkeypatch.setattr(model, "_plan_cpu_prefix", None)
    with pytest.raises(TypeError, match="CPU prefix"):
        _engine(model, max_vision_batch_tiles=2)
