"""Test the scheduler's lease transactions independently of attention math."""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation.prefill_inputs import kv_bytes_per_token
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits


BACKENDS = ["paged"]
if torch.cuda.is_available() and not torch.version.hip:
    BACKENDS.append("paged_cuda")


def make_model(backend):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        config = AutoConfig.for_model("llama4", text_config=dict(
            pad_token_id=0, floor_scale=4, attn_scale=16., attention_chunk_size=4,
        ))
        model = AutoModelForImageTextToText.from_config(config).eval()
        return model.to("cuda" if backend == "paged_cuda" else "cpu")


def enqueue(engine, name, n=4, limit=3):
    engine.submit(name, [[41 + n] * n], namespace="ns", max_new_tokens=limit, stop_token_ids=())


def test_backend_and_page_footprint():
    model = make_model("paged")
    unit = kv_bytes_per_token(model)
    cfg = ContinuousLimits(max_kv_bytes=unit * 11)
    with pytest.raises(ValueError, match="paged"):
        ContinuousBatcher(model, cfg, decode_backend="auto")
    with pytest.raises(ValueError, match="CUDA"):
        ContinuousBatcher(model, cfg, decode_backend="paged_cuda", page_size=4)
    for page_size in (True, 1.5, 0, 12):
        with pytest.raises(ValueError, match="page"):
            ContinuousBatcher(model, cfg, decode_backend="paged", page_size=page_size)
    packed = ContinuousBatcher(model, cfg)
    assert packed.pool_bytes == 0
    engine = ContinuousBatcher(model, cfg, decode_backend="paged", page_size=4)
    assert engine.pool_bytes == unit * 8
    with pytest.raises(ValueError, match="budget"):
        enqueue(engine, "overflow", 7, 3)
    enqueue(engine, "a", 6, 3)
    enqueue(engine, "b", 1, 2)
    assert [e.request_id for e in engine.step()] == ["a"]
    assert engine.info().active_kv_bytes == unit * 8
    assert engine.info().used_kv_bytes == unit * 6
    engine.step()
    assert [e.request_id for e in engine.step()] == ["a", "b"]
    assert engine.info().active_kv_bytes == unit * 4
    assert engine._arena.leased_pages == 1
    old = engine._active["b"].slot
    allocation = engine._arena._storage.data_ptr()
    engine.reset()
    assert engine.idle and engine._arena._storage.data_ptr() == allocation
    with pytest.raises(ValueError, match="Stale"):
        engine._arena._table([old])


@pytest.mark.parametrize("backend", BACKENDS)
def test_exact_decode_work_and_independent_nope_boundaries(backend):
    model = make_model(backend)
    cfg = ContinuousLimits(max_kv_bytes=32 * kv_bytes_per_token(model), max_decode_tokens=11)
    packed = ContinuousBatcher(model, cfg)
    paged = ContinuousBatcher(model, cfg, decode_backend=backend, page_size=4)
    for engine in (packed, paged):
        enqueue(engine, "a", 2)
        enqueue(engine, "b", 7)
        engine.step()
    first, second = packed.step(), paged.step()
    assert packed.last_step.decode_groups == (("a",), ("b",))
    assert paged.last_step.decode_groups == (("a", "b"),)
    assert paged.last_step.decode_tokens == 11
    for a, b in zip(first, second, strict=True):
        assert a.token_id == b.token_id and abs(a.logprob - b.logprob) < 3e-5
    paged.step()
    assert len(paged.last_step.decode_groups) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_reuse_fragmented_pages_and_compare_every_layer(backend, monkeypatch):
    model = make_model(backend)
    cfg = ContinuousLimits(max_kv_bytes=kv_bytes_per_token(model) * 32, max_active=4)
    paged = ContinuousBatcher(model, cfg, decode_backend=backend, page_size=4)
    packed = ContinuousBatcher(model, cfg)
    for server in (paged, packed):
        for name in ("a", "b", "c", "d"):
            enqueue(server, name, 3, 5)
        server.step()
        for name in ("a", "c"):
            assert server.cancel(name)
        enqueue(server, "e", 7, 6)

    # Reuse two separated two-page holes for one longer history. Poison
    # every free byte. A mistaken padded read would now see a NaN.
    arena = paged._arena
    arena._storage[:, :8].fill_(float("nan"))
    arena._storage[:, 16:24].fill_(float("nan"))
    seen = False
    while not packed.idle:
        expected = packed.step()
        with monkeypatch.context() as patch:
            def reject(*args, **kwargs):
                raise AssertionError("Dense history reconstruction in the paged path")

            patch.setattr(model, "decode", reject)
            patch.setattr("coai.inference.continuous.pack_slots", reject)
            actual = paged.step()
        assert [(e.request_id, e.index, e.token_id) for e in expected] == [
            (e.request_id, e.index, e.token_id) for e in actual
        ]
        for ref, result in zip(expected, actual, strict=True):
            assert abs(ref.logprob - result.logprob) < 3e-5
        assert set(paged._active) == set(packed._active)
        for name, row in paged._active.items():
            visible = packed._active[name].slot.view()
            n = row.slot.length
            assert visible.length == n
            torch.testing.assert_close(row.slot.cursor, visible.next_position)
            pages = arena._leases[row.slot.lease]
            if name == "e":
                seen = True
                assert pages == (0, 1, 4)
            positions = [p * 4 + i for p in pages for i in range(4)][:n]
            for layer, record in enumerate(visible.kv.layers):
                for index, key in enumerate(("key", "value")):
                    block = arena._storage[2 * layer + index, positions].transpose(0, 1)
                    torch.testing.assert_close(block, record[key][0], atol=3e-5, rtol=3e-5)
    assert seen and paged.idle and not arena.leased_pages


@pytest.mark.parametrize("backend", BACKENDS)
def test_release_provisional_pages_if_capture_fails(backend, monkeypatch):
    model = make_model(backend)
    cfg = ContinuousLimits(max_kv_bytes=16 * kv_bytes_per_token(model))
    engine = ContinuousBatcher(model, cfg, decode_backend=backend, page_size=4)
    for name in ("first", "second"):
        enqueue(engine, name)
    arena = engine._arena
    capture = arena.capture

    def fail_after_copy(*args, **kwargs):
        result = capture(*args, **kwargs)
        if arena.leased_pages == 4:
            raise MemoryError("failed prefill")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(arena, "capture", fail_after_copy)
        with pytest.raises(AdmissionError) as err:
            engine.step()
    assert not err.value.events and not arena.leased_pages
    assert engine.info().waiting == 2
    assert len(engine.step()) == 2
    assert arena.leased_pages == 4
    assert engine.clear_namespace("ns") == 2
    assert engine.idle and not arena.leased_pages


@pytest.mark.parametrize("backend", BACKENDS)
def test_failed_decode_rolls_back_all_logical_cursors(backend, monkeypatch):
    model = make_model(backend)
    cfg = ContinuousLimits(max_kv_bytes=16 * kv_bytes_per_token(model), max_decode_tokens=8)
    server = ContinuousBatcher(model, cfg, decode_backend=backend, page_size=3)
    baseline = ContinuousBatcher(model, cfg)
    for engine in (server, baseline):
        enqueue(engine, "short", 3)
        enqueue(engine, "long", 4)
        engine.step()
    before = server.info()
    decode = server._arena.decode
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = decode(*args, **kwargs)
        if calls == 2:
            raise MemoryError("after staged writes")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(server._arena, "decode", fail_second)
        with pytest.raises(MemoryError):
            server.step()
    assert server.info() == before
    assert calls == 2
    while not baseline.idle:
        for a, b in zip(server.step(), baseline.step(), strict=True):
            assert (a.index, a.token_id) == (b.index, b.token_id)
            assert abs(a.logprob - b.logprob) < 3e-5
    assert server.idle and not server._arena.leased_pages
