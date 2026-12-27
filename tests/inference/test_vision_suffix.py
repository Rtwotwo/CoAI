"""Validate shared image work independently from the decoder's KV cache."""

import pytest
import torch

from coai.generation import vision_suffix
from coai.generation.decode_slots import _checked_planes
from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.paged_continuous import _prepare
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits, VisionInfo
from coai.kernels import PagedExtend


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = ["paged"] + (["paged_cuda"] if CUDA else [])


def _engine(family="qwen3_vl", backend="paged", **options):
    device = torch.device("cuda" if backend == "paged_cuda" else "cpu")
    model, source, _, _ = _prepare(family, 314, (128, 21, 17), 6, 7, device)
    limits = ContinuousLimits(4096 * kv_bytes_per_token(model), max_active=8,
                              max_prefill_tokens=2048, resident_bytes=0)
    policy = dict(share_prefix_pages=True, direct_suffix=True, batch_shared_prefill=True,
                  batch_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20)
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=7, **(policy | options))
    return engine, source[0][0], source[1][0]


def _queue(engine, key, row, length=3, namespace="shared"):
    engine.submit(key, row, namespace=namespace, max_new_tokens=length, stop_token_ids=())


def _finish(engine):
    events = []
    while not engine.idle:
        batch = engine.step()
        assert batch
        events.extend(batch)
    return events


def _released(engine):
    arena = engine._arena
    assert not engine.info().active_kv_bytes and not engine.info().resident_bytes
    assert not (arena._pinned or arena._leases or arena._index or arena._keys or arena._readers)
    assert arena.leased_pages == 0 and len(set(arena._free)) == arena._next


def _kv(engine, name):
    slot = engine._active[name].slot
    arena = engine._arena
    pages = arena._leases[slot.lease]
    cols = [page * arena.page_size + i for page in pages for i in range(arena.page_size)]
    return arena._storage[:, cols[:slot.length]].transpose(1, 2).unsqueeze(1)


def _check_native(engine, prompt, name, emitted):
    """Recompute the entire sequence with teacher forcing and no shared state."""
    model = engine.model
    device = model.embedding.weight.device
    tokens = torch.tensor([[e.token_id for e in emitted]], device=device)
    inputs = {k: v.to(device) for k, v in prompt.items()}
    inputs["input_ids"] = torch.cat([inputs["input_ids"], tokens[:, :-1]], 1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
    logits = model(**inputs)[0, -len(emitted):].float().clone()
    logits[:, list(model.config.media_ids)] = -torch.inf
    scores, ids = logits.log_softmax(-1).max(-1)
    torch.testing.assert_close(ids, tokens[0])
    torch.testing.assert_close(scores, scores.new_tensor([e.logprob for e in emitted]), atol=3e-5, rtol=0)
    assert [(e.request_id, e.index) for e in emitted] == [(name, i) for i in range(3)]


def _unexpected(*args, **kwargs):
    pytest.fail("A warm edit must use the saved layout and resident visual embeddings")


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("retain", [False, True])
@torch.no_grad()
def test_mixed_edits_match_full_forward_and_all_kv_planes(family, backend, retain, monkeypatch):
    engine, a, b = _engine(family, backend, vision_cache_bytes=(1 << 20) if retain else 0)
    model = engine.model
    parents = [[a, [44] * 67 + [50] * 8], [b, [45] * 83 + [51] * 9]]
    for key, row in zip(("a", "b"), parents, strict=True):
        _queue(engine, key, row, length=6)
    assert len(engine.step()) == 2
    cold = engine.vision_info()
    assert isinstance(cold, VisionInfo)
    # Llama 4 expands the rectangular first image into two crops and
    # an overview. The second image is a singleton in all ten families.
    units = 4 if family == "llama4" else 2
    assert (cold.batches, cold.misses, cold.peak_batch_images) == (1, units, units)
    assert cold.images == (units if retain else 0)
    assert bool(cold.tensor_bytes) == retain

    rows = [[a, [44] * 67 + [52]], [a, [44] * 67 + [53], b, [43] * 7],
            [b, [45] * 83 + [54] * 23, a, [35] * 4],
            [a, [44] * 67 + [55] * 18, b, [45] * 2, b.clone(), [53]]]
    prompts = encode_prompts(model.config, rows)
    for i, row in enumerate(rows):
        _queue(engine, str(i), row)
    with monkeypatch.context() as patch:
        patch.setattr(model, "plan_prefix", _unexpected)
        if retain:
            patch.setattr(vision_suffix, "_encode", _unexpected)
        events = list(engine.step())
    assert [e.request_id for e in events] == ["a", "b", "0", "1", "2", "3"]
    assert engine.page_info().suffix_rows == 4 and engine.page_info().suffix_batches == 1
    assert all(0 < e.matched_tokens < e.prompt_tokens for e in events[2:])
    work = engine.vision_info()
    assert work.tensor_bytes == cold.tensor_bytes
    if retain:
        assert (work.batches, work.misses, work.hits, work.coalesced) == (1, units, units + 2, 0)
    else:
        assert (work.batches, work.misses, work.hits, work.coalesced) == (2, 2 * units, 0, 2)
        assert work.bypasses == 2 * units
    for key in ("a", "b"):
        assert engine.cancel(key)
    for i, prompt in enumerate(prompts):
        inputs = {k: v.to(model.embedding.weight.device) for k, v in prompt.items()}
        _, expected = model.prefill(**inputs)
        torch.testing.assert_close(engine._active[str(i)].slot.cursor, expected.next_position)
        torch.testing.assert_close(_kv(engine, str(i)), torch.stack(_checked_planes(expected, 1)),
                                   atol=3e-5, rtol=3e-5)
    events += _finish(engine)
    for i, prompt in enumerate(prompts):
        _check_native(engine, prompt, str(i), [e for e in events if e.request_id == str(i)])
    _released(engine)
    engine.clear_namespace("shared")
    assert not engine.vision_info().tensor_bytes


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("failure", ["nan", "shape", "tower", "language"])
def test_failed_batch_retries_without_poisoning_the_store(backend, failure, monkeypatch):
    engine, a, b = _engine(backend=backend, max_vision_batch_images=1)
    _queue(engine, "live", [[44] * 58 + [50]], length=6)
    engine.step()
    for key, marker, image in (("a", 51, a), ("b", 52, b)):
        _queue(engine, key, [[44] * 58 + [marker], image, [49]])
    encode = vision_suffix._encode
    calls = 0

    def inject(*args):
        nonlocal calls
        calls += 1
        values = encode(*args)
        if calls == 2:
            if failure == "tower":
                raise MemoryError("injected second tower call")
            if failure == "nan":
                return [values[0] * torch.nan]
            if failure == "shape":
                return [values[0][:-1]]
        return values

    def fail_language(*args, **kwargs):
        raise MemoryError("injected after vision")

    with monkeypatch.context() as patch:
        patch.setattr(vision_suffix, "_encode", inject)
        if failure == "language":
            patch.setattr(PagedExtend, "attend", fail_language)
        with pytest.raises(AdmissionError) as exc:
            engine.step()
    cause = {"shape": ValueError, "nan": FloatingPointError}.get(failure, MemoryError)
    assert isinstance(exc.value.__cause__, cause)
    assert calls == 2 and exc.value.request_ids == ("a", "b")
    assert [(e.request_id, e.index) for e in exc.value.events] == [("live", 1)]
    assert engine.info().waiting == 2 and len(engine._arena._leases) == 1
    assert engine.vision_info().images == (2 if failure == "language" else 0)
    with monkeypatch.context() as patch:
        if failure == "language":
            patch.setattr(vision_suffix, "_encode", _unexpected)
        assert [e.request_id for e in engine.step()] == ["live", "a", "b"]
    assert engine.vision_info().peak_batch_images == 1
    assert engine.vision_info().images == 2
    assert engine.vision_info().hits == (2 if failure == "language" else 0)
    _finish(engine)
    _released(engine)


def test_projection_quota_is_local_even_when_global_room_remains():
    probe, a, _ = _engine()
    _queue(probe, "size", [a, [42]])
    _finish(probe)
    unit = probe.vision_info().tensor_bytes
    assert unit > 0
    engine, a, _ = _engine(vision_cache_bytes=3 * unit, max_namespace_vision_bytes=unit,
                            batch_shared_prefill=False, batch_suffix=False)
    for i, (tenant, image) in enumerate([("left", a), ("right", a), ("left", a.flip(-1)), ("right", a.clone())]):
        _queue(engine, str(i), [[40 + i], image, [53]], namespace=tenant)
        _finish(engine)
    info = engine.vision_info()
    assert (info.images, info.tensor_bytes, info.misses, info.hits, info.evictions) == (2, 2 * unit, 3, 1, 1)
    engine.clear_namespace("right")
    assert engine.vision_info().tensor_bytes == unit
    with torch.no_grad():
        engine.model.embedding.weight.add_(0.01)
    with pytest.raises(RuntimeError, match="reset"):
        _queue(engine, "stale", [a, [52]])
    engine.reset()
    assert engine.vision_info().tensor_bytes == engine.vision_info().hits == engine.vision_info().batches == 0


@pytest.mark.parametrize("options", [
    {"batch_vision": 1}, {"direct_suffix": False, "batch_suffix": False},
    {"max_vision_batch_images": True}, {"max_vision_batch_images": 0},
    {"vision_cache_bytes": False}, {"vision_cache_bytes": -1}, {"max_namespace_vision_bytes": -1},
    {"max_namespace_vision_bytes": 1 << 21}, {"batch_vision": False},
])
def test_bad_policies_fail_before_scheduling(options):
    with pytest.raises(ValueError, match="vision|direct_suffix"):
        _engine(**options)


def test_disabled_does_not_publish_an_empty_report():
    engine, _, _ = _engine(batch_vision=False, vision_cache_bytes=0)
    with pytest.raises(RuntimeError, match="batch_vision"):
        engine.vision_info()
