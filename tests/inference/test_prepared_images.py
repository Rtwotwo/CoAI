"""Compare native CPU expansions, page identities and generation after registration."""

from dataclasses import replace
import pickle

import pytest
import torch

from coai.generation import shared_pages
from coai.generation.prefill_inputs import PREFILL_FAMILIES, _PROCESSORS, encode_prompts
from coai.harness.kv.paged_continuous import _prepare
from coai.inference import ContinuousBatcher, ContinuousLimits, PreparedImage, PreparedImageInfo


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() and not torch.version.hip else ["cpu"]
LIMITS = ContinuousLimits(12 << 20, max_active=6, resident_bytes=5 << 20)


def _fixture(family="llava", device="cpu"):
    model, rows, _, _ = _prepare(family, 314, (256, 21, 17), 6, 7, torch.device(device))
    return model, rows[0][0], rows[1][0]


def _engine(model, limits=LIMITS, **kwargs):
    return ContinuousBatcher(
        model, limits, decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=7, share_prefix_pages=True, plan_on_cpu=True, batch_shared_prefill=True,
        direct_suffix=True, batch_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=1 << 20, **kwargs,
    )


def _submit(engine, row, name="first", namespace="album"):
    engine.submit(name, row, max_new_tokens=4, stop_token_ids=(), namespace=namespace)
    return engine._waiting[name]


def _drain(engine):
    results = []
    while not engine.idle:
        for event in engine.step():
            results.append((event.request_id, event.index, event.token_id, event.logprob,
                            event.prompt_tokens, event.matched_tokens, event.finish_reason))
    return results


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_native_layout_and_replay_after_source_mutation_and_release(family, device):
    model, first, second = _fixture(family, device)
    a, b = first.clone(), second.clone()
    expected, engine = _engine(model), _engine(model)
    one = engine.prepare_image(a, namespace="album")
    two = engine.prepare_image(b, namespace="album")
    a.zero_()
    b.fill_(3)
    prefix = [42] * 21
    pairs = [
        ([[37], first, prefix], [[37], one, prefix]),
        ([[37], first, prefix + [43], second, [51]], [[37], one, prefix + [43], two, [51]]),
        ([second, [52], first, [53], first, [54]], [two, [52], first.clone(), [53], one, [54]]),
    ]
    for i, (raw, prepared) in enumerate(pairs):
        caller = _submit(expected, raw, str(i))
        actual = _submit(engine, prepared, str(i))
        assert actual.layout == caller.layout
        assert actual.nbytes == caller.nbytes
        torch.testing.assert_close(actual.prompt, caller.prompt, atol=0, rtol=0)
        if i == 0:
            assert _drain(engine) == _drain(expected)
    assert engine.prepared_image_info().uses == 5
    assert engine.release_image(one, namespace="album")
    assert engine.release_image(two, namespace="album")
    assert engine.prepared_image_info().tensor_bytes == 0
    assert engine.info().waiting_bytes == expected.info().waiting_bytes > 0
    results = _drain(engine)
    assert results == _drain(expected)
    assert any(result[5] for result in results)
    assert engine.page_info() == expected.page_info()
    assert engine.vision_info() == expected.vision_info()
    engine.clear_namespace("album")
    assert not engine.vision_info().tensor_bytes
    assert not engine.info().resident_bytes


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_native_singleton_key_without_reprocessing_or_second_media_lookup(family, monkeypatch):
    model, a, _ = _fixture(family)
    engine = _engine(model)
    handle = engine.prepare_image(a, namespace="album")
    original = _submit(engine, [[37], a, [53]])
    hashed = []
    native = shared_pages.block_identity

    def track(*args, **kwargs):
        hashed.append(kwargs["kind"])
        return native(*args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("An already registered image was processed a second time")

    monkeypatch.setattr(_PROCESSORS[family], "__call__", unexpected)
    monkeypatch.setattr(shared_pages, "block_identity", track)
    cached = _submit(engine, [[37], handle, [53]], "copy")
    assert original.layout is cached.layout
    assert sorted(hashed) == ["attention_mask", "input_ids"]
    changed = _submit(engine, [[37], handle, [54]], "edit")
    assert changed.layout.keys[-1] != original.layout.keys[-1]
    assert engine.clear_namespace("album") == 3
    assert engine.prepared_image_info().released == 1


@pytest.mark.parametrize("mode", ["packed", "paged", "shared"])
def test_registration_without_cpu_planning(mode):
    model, a, _ = _fixture("qwen3_vl")
    options = dict(decode_backend="packed" if mode == "packed" else "paged",
                   share_prefix_pages=mode == "shared", max_prepared_image_bytes=1 << 20)
    engine = ContinuousBatcher(model, LIMITS, **options)
    raw = ContinuousBatcher(model, LIMITS, **options)
    handle = engine.prepare_image(a, namespace="album")
    _submit(engine, [handle, [44]])
    _submit(raw, [a, [44]])
    assert _drain(engine) == _drain(raw)
    assert engine.prepared_image_info().uses == 1


def test_handle_identity_namespace_and_expiry():
    model, image, _ = _fixture()
    engine, other = _engine(model), _engine(model)
    one = engine.prepare_image(image, namespace="album")
    two = engine.prepare_image(image, namespace="private")
    with pytest.raises(TypeError, match="local"):
        pickle.dumps(one)
    assert not hasattr(one, "__dict__")
    for owner, handle in [(engine, two), (engine, PreparedImage()), (other, one)]:
        with pytest.raises(ValueError, match="Invalid prepared"):
            _submit(owner, [handle])
        assert not owner.release_image(handle, namespace="album")
        assert owner.idle and not owner.prepared_image_info().uses
    _submit(engine, [one, [52]])
    engine.step()
    _submit(engine, [two, [52]], "second", "private")
    assert engine.clear_namespace("album") == 1
    assert engine.prepared_image_info().images == 1
    with pytest.raises(ValueError, match="Invalid prepared"):
        _submit(engine, [one])
    assert len(_drain(engine)) == 4
    assert engine.release_image(two, namespace="private")
    assert not engine.release_image(two, namespace="private")
    three = engine.prepare_image(image, namespace="album")
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    with pytest.raises(RuntimeError, match="reset"):
        _submit(engine, [three])
    engine.reset()
    assert engine.prepared_image_info() == PreparedImageInfo(0, 0, 1 << 20, 0, 0, 0)
    with pytest.raises(ValueError, match="Invalid prepared"):
        _submit(engine, [three])


@pytest.mark.parametrize("total, tenant", [
    (-1, None), (True, None), (0, 1), (32, False), (32, 0), (32, 33), (32.0, 8),
])
def test_invalid_limits(total, tenant):
    model, _, _ = _fixture()
    with pytest.raises(ValueError, match="prepared_image_bytes"):
        ContinuousBatcher(model, LIMITS, max_prepared_image_bytes=total,
                          max_namespace_prepared_image_bytes=tenant)


def test_disabled_and_capacity_errors_are_transactional():
    model, image, _ = _fixture()
    disabled = ContinuousBatcher(model, LIMITS)
    assert disabled.prepared_image_info().max_bytes == 0
    with pytest.raises(RuntimeError, match="max_prepared"):
        disabled.prepare_image(image, namespace="album")
    _submit(disabled, [image, [33]])
    assert disabled.cancel("first")
    prompt, = encode_prompts(model.config, [[image]])
    size = sum(x.numel() * x.element_size() for x in prompt.values())
    engine = ContinuousBatcher(model, replace(LIMITS, max_waiting_bytes=size + 9),
                               max_prepared_image_bytes=2 * size, max_namespace_prepared_image_bytes=size)
    one = engine.prepare_image(image, namespace="album")
    two = engine.prepare_image(image, namespace="other")
    before = engine.prepared_image_info()
    assert before.tensor_bytes == before.max_bytes == 2 * size
    with pytest.raises(BufferError):
        engine.prepare_image(image, namespace="third")
    assert before == engine.prepared_image_info()
    assert engine.release_image(two, namespace="other")
    with pytest.raises(BufferError):
        engine.prepare_image(image, namespace="album")
    assert engine.prepared_image_info().prepared == 2
    with pytest.raises(BufferError):
        _submit(engine, [one, [33], one])
    assert not engine.prepared_image_info().uses and not engine.info().waiting_bytes
    _submit(engine, [one, [33]])
    assert engine.info().waiting_bytes == size + 9
    with pytest.raises(BufferError):
        _submit(engine, [one], "another")
    assert engine.cancel("first")
    assert not engine.info().waiting_bytes and engine.prepared_image_info().uses == 1
    assert engine.prepared_image_info().images == 1


def test_ragged_canvas_is_charged_before_packing(monkeypatch):
    from coai.inference import prepared

    model, wide, _ = _fixture("mistral3")
    tall = wide.transpose(-1, -2)
    prompt, = encode_prompts(model.config, [[wide, [55], tall]])
    required = sum(x.numel() * x.element_size() for x in prompt.values())
    engine = _engine(model, replace(LIMITS, max_waiting_bytes=required - 1))
    one, two = [engine.prepare_image(x, namespace="album") for x in (wide, tall)]
    assert engine.prepared_image_info().tensor_bytes < required - 1
    monkeypatch.setattr(prepared, "_pack_pixels", lambda *_: pytest.fail("oversized canvas allocated"))
    with pytest.raises(BufferError):
        _submit(engine, [one, [55], two])
    assert not engine.info().waiting_bytes and not engine.prepared_image_info().uses


def test_invalid_media_tokens_and_plan_failures_do_not_charge_uses(monkeypatch):
    model, image, _ = _fixture("qwen3_vl")
    engine = _engine(model)
    for invalid in ("text", image[0], image * torch.nan, image.to("meta")):
        with pytest.raises((TypeError, ValueError)):
            engine.prepare_image(invalid, namespace="album")
    with pytest.raises(ValueError):
        engine.prepare_image(image, namespace=" ")
    assert engine.prepared_image_info().prepared == 0
    handle = engine.prepare_image(image, namespace="album")
    for bad in ("abc", [model.config.image_token_id], [model.config.vocab_size], [-1]):
        with pytest.raises(ValueError):
            _submit(engine, [handle, bad])

    def fail(*args):
        raise RuntimeError("planned fault")

    monkeypatch.setattr(model, "_plan_cpu_prefix", fail)
    with pytest.raises(RuntimeError, match="planned fault"):
        _submit(engine, [handle, [53]])
    assert not engine.prepared_image_info().uses
    assert engine.idle and engine.info().waiting_bytes == 0
