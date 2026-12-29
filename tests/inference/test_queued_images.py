"""Prove queue sharing through physical storage, reservation and execution checks."""

from dataclasses import replace
import weakref

import pytest
import torch

from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts
from coai.harness.kv.paged_continuous import _prepare
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits, QueuedImageInfo


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() and not torch.version.hip else ["cpu"]
LIMITS = ContinuousLimits(8 << 20, max_active=6, resident_bytes=2 << 20)
EMPTY = QueuedImageInfo(0, 0, 0, 0, 0, 0)


def _fixture(family="llava", device="cpu"):
    model, rows, _, _ = _prepare(family, 314, (512, 21, 17), 6, 7, torch.device(device))
    a, b = rows[0][0], rows[1][0]
    if family in ("smolvlm", "idefics3"):
        b = b[:, :8]
    if family in ("qwen2_5_vl", "qwen3_vl"):
        a = a.repeat(1, 1, 2)
    return model, a, b


def _server(model, share=True, limits=LIMITS, budget=4 << 20, tenant=None):
    return ContinuousBatcher(
        model, limits, page_size=7, share_prefix_pages=True, plan_on_cpu=True,
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        batch_shared_prefill=True, direct_suffix=True, batch_suffix=True, batch_vision=True,
        max_prepared_image_bytes=budget, max_namespace_prepared_image_bytes=tenant,
        vision_cache_bytes=1 << 20, reuse_image_spans=True, share_queued_images=share,
    )


def _put(engine, key, row, namespace="box"):
    engine.submit(key, row, namespace=namespace, max_new_tokens=3, stop_token_ids=())
    return engine._waiting[key].layout


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def _tokens(server):
    return [(e.request_id, e.index, e.token_id, e.logprob, e.matched_tokens, e.finish_reason)
            for e in server.step()]


def _planes(engine, name):
    arena = engine._arena
    slot = engine._active[name].slot
    indices = [p * arena.page_size + i for p in arena._leases[slot.lease] for i in range(arena.page_size)]
    return slot.cursor, arena._storage[:, indices[:slot.length]]


def _drain(reference, actual):
    while not reference.idle or not actual.idle:
        assert _tokens(reference) == _tokens(actual)
        assert reference._active.keys() == actual._active.keys()
        assert reference.page_info() == actual.page_info()
        assert reference.vision_info() == actual.vision_info()
        for key in reference._active:
            torch.testing.assert_close(_planes(reference, key), _planes(actual, key), rtol=0, atol=0)


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_views_follow_repeated_and_reordered_images_across_kv_edits(family, device):
    model, a, b = _fixture(family, device)
    ref, shared = _server(model, False), _server(model)
    x, y = [shared.prepare_image(image, namespace="box") for image in (a, b)]
    pixels = {_storage(shared._images._entries[h].prompt["pixel_values"]) for h in (x, y)}
    assert len(pixels) == 2
    prefix = [49] * 35
    assert _put(ref, "parent", [prefix, a, [44]]) == _put(shared, "parent", [prefix, x, [44]])
    _drain(ref, shared)
    assert shared.queued_image_info() == EMPTY
    widths = []
    for n, (ordinary, borrowed) in enumerate((
        ([prefix, a, [45], b, [52], a], [prefix, x, [45], y, [52], x]),
        ([prefix, b, [45], a], [prefix, y, [45], x]),
        ([[51] * 14, b, [58]], [[51] * 14, y, [58]]),
    )):
        layout = _put(shared, str(n), borrowed)
        assert layout == _put(ref, str(n), ordinary)
        widths.append(layout.length)
        view = shared._waiting[str(n)].prompt
        assert set(view) == {"input_ids", "attention_mask"}
        assert set(view.sources) == {span.start for span in layout.images}
        for source in view.sources.values():
            assert _storage(source.pixels) in pixels
            if source.mask is not None:
                assert _storage(source.mask) in {
                    _storage(shared._images._entries[h].prompt["pixel_attention_mask"]) for h in (x, y)
                }
    info = shared.queued_image_info()
    assert (info.requests, info.references, info.images) == (3, 6, 2)
    assert shared.info().waiting_bytes == sum(widths) * 9
    assert info.avoided_bytes == ref.info().waiting_bytes - shared.info().waiting_bytes
    assert shared.release_image(x, namespace="box") and shared.release_image(y, namespace="box")
    assert shared.prepared_image_info().images == 0
    assert shared.prepared_image_info().tensor_bytes == shared.queued_image_info().retired_bytes > 0
    a.zero_()
    b.zero_()
    _drain(ref, shared)
    assert shared.queued_image_info() == EMPTY and not shared.prepared_image_info().tensor_bytes
    assert shared.info().completed == 4 and not shared.info().waiting_bytes


def test_revoked_storage_is_charged_until_last_reader_across_namespaces():
    model, image, _ = _fixture()
    prompt, = encode_prompts(model.config, [[image]])
    size = sum(x.numel() * x.element_size() for x in prompt.values())
    width = prompt["input_ids"].numel()
    limits = replace(LIMITS, max_waiting_bytes=(width * 3 + 2) * 9)
    server = _server(model, limits=limits, budget=2 * size, tenant=size)
    h = server.prepare_image(image, namespace="box")
    _put(server, "x", [h, [44], h])
    _put(server, "y", [h, [45]])
    assert server.info().waiting_bytes == limits.max_waiting_bytes
    with pytest.raises(BufferError):
        _put(server, "fails", [h])
    assert server.queued_image_info().references == 3 and server.prepared_image_info().uses == 3
    assert not server.release_image(h, namespace="other")
    assert server.release_image(h, namespace="box")
    assert not server.release_image(h, namespace="box")
    record = weakref.ref(server._images._retired[h])
    assert server.queued_image_info().retired_bytes == size
    with pytest.raises(BufferError):
        server.prepare_image(image, namespace="box")
    second = server.prepare_image(image, namespace="other")
    with pytest.raises(BufferError):
        server.prepare_image(image, namespace="third")
    assert server.cancel("x")
    assert record() is not None and server.queued_image_info().references == 1
    with pytest.raises(ValueError, match="Invalid prepared"):
        _put(server, "revoked", [h])
    assert server.cancel("y")
    assert record() is None and server.queued_image_info() == EMPTY
    assert server.prepared_image_info().tensor_bytes == size
    another = server.prepare_image(image, namespace="box")
    _put(server, "one", [another])
    _put(server, "two", [second], "other")
    assert server.clear_namespace("box") == 1
    assert server.queued_image_info().images == 1
    assert server.clear_namespace("other") == 1
    assert not server.prepared_image_info().tensor_bytes and server.queued_image_info() == EMPTY


def test_failed_admission_preserves_readers_and_retry_consumes_them_once(monkeypatch):
    model, image, _ = _fixture("qwen3_vl")
    server = _server(model)
    h = server.prepare_image(image, namespace="box")
    _put(server, "x", [h, [44]])
    server.release_image(h, namespace="box")
    info = server.queued_image_info()
    assert info.references == 1 and info.retired_images == 1

    def fault(*args, **kwargs):
        raise RuntimeError("simulated vision failure")

    with monkeypatch.context() as patch:
        patch.setattr(server._arena.vision, "prepare", fault)
        with pytest.raises(AdmissionError, match="Prefill failed"):
            server.step()
    assert server.queued_image_info() == info and server.info().waiting == 1
    assert len(server.step()) == 1 and server.info().active == 1
    assert server.queued_image_info() == EMPTY and not server.prepared_image_info().tensor_bytes
    assert server.cancel("x")
    other = server.prepare_image(image, namespace="box")
    _put(server, "next", [other])
    server.release_image(other, namespace="box")
    server.reset()
    assert server.idle and not server.prepared_image_info().tensor_bytes
    assert server.queued_image_info() == EMPTY


def test_raw_or_converted_media_falls_back_to_private_storage():
    model, image, other = _fixture("qwen3_vl")
    server, ref = _server(model), _server(model, False)
    h = server.prepare_image(image, namespace="box")
    k = server.prepare_image(other.double(), namespace="box")
    assert _put(server, "x", [h, [44], other]) == _put(ref, "x", [image, [44], other])
    assert _put(server, "y", [h, [45], k]) == _put(ref, "y", [image, [45], other.double()])
    assert server.queued_image_info() == EMPTY
    assert server.info().waiting_bytes == ref.info().waiting_bytes
    assert server.release_image(h, namespace="box") and server.release_image(k, namespace="box")
    assert server.prepared_image_info().tensor_bytes == 0
    other.zero_()
    _drain(ref, server)


def test_queue_policy_requires_registered_spans_and_projection_batches():
    model, _, _ = _fixture()
    for share, spans, vision in [(1, True, True), (True, False, True), (True, True, False)]:
        with pytest.raises(ValueError, match="share_queued_images"):
            ContinuousBatcher(model, LIMITS, decode_backend="paged", share_prefix_pages=True,
                              plan_on_cpu=True, direct_suffix=True, max_prepared_image_bytes=1 << 20,
                              batch_vision=vision, reuse_image_spans=spans, share_queued_images=share)
