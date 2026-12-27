"""Ordering and lifetime contracts for concurrent CUDA prefix readers.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html

Timing is deliberately absent from these assertions. Even an accidentally
synchronized driver must issue the right waits and register every storage.
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache, PrefixHandoff
from coai.generation.prefix.features import ProjectedInput, ProjectionStore
from coai.generation.prefix.streams import Publication, publishing


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA streams required")


def _requests(device):
    cfg = AutoConfig.for_model("llama4")
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    image = torch.linspace(-1, 1, 3 * 16 * 32).reshape(3, 16, 32)
    prompt = Llama4Processor(cfg)([[[1, 2], image, [5, 6]]], device=device)
    return model, prompt


def _audit(monkeypatch):
    """Observe actual driver-facing calls while preserving their effects."""
    waits, uses = [], []
    wait = torch.cuda.Stream.wait_event
    record = torch.Tensor.record_stream

    def observe_wait(stream, event):
        waits.append((stream.cuda_stream, event))
        return wait(stream, event)

    def observe_use(tensor, stream):
        uses.append((stream.cuda_stream, tensor.untyped_storage().data_ptr()))
        return record(tensor, stream)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", observe_wait)
    monkeypatch.setattr(torch.Tensor, "record_stream", observe_use)
    return waits, uses


def test_cpu_does_not_construct_streams_or_copy_results(monkeypatch):
    model, prompt = _requests("cpu")
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)

    def forbid(*args, **kwargs):
        raise AssertionError("CPU inference must not use CUDA streams")

    monkeypatch.setattr(torch.cuda, "current_stream", forbid)
    result = store.prefill(prompt, namespace="a")
    handle = result.handoff()
    store.clear()
    assert handle.acquire() is result
    assert handle.acquire().cache is result.cache
    assert not store._features._ready
    with pytest.raises(TypeError):
        PrefixHandoff(result.cache)


@cuda
def test_publication_fails_closed_and_preserves_completed_inserts():
    x = torch.ones(1, device="cuda")
    incomplete = Publication(x)
    with pytest.raises(RuntimeError, match="incomplete"):
        incomplete.reader()
    with pytest.raises(ArithmeticError):
        with publishing(x) as done:
            x.add_(1)
            raise ArithmeticError("abort after one successful insertion")
    assert done.reader() is None
    with pytest.raises(RuntimeError, match="reused"):
        done.seal()
    with torch.cuda.stream(torch.cuda.Stream()):
        assert done.reader() == torch.cuda.current_stream()
        assert x.item() == 2


@cuda
@pytest.mark.parametrize("packed,coalesce", [(True, True), (True, False), (False, False)])
def test_exact_hit_waits_for_one_writer_and_tracks_all_storage(monkeypatch, packed, coalesce):
    model, prompt = _requests("cuda")
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, packed_kv=packed,
                                  coalesce_kv=coalesce, max_feature_bytes=1 << 16)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (producer, consumer):
        stream.wait_stream(torch.cuda.current_stream())
    waits, uses = _audit(monkeypatch)
    with torch.cuda.stream(producer):
        first = store.prefill(prompt, namespace="a")
        second = store.prefill(prompt, namespace="a")
        assert second.usage.matched_tokens == first.usage.valid_tokens
        issued = first.handoff()
        assert issued.acquire() is first
    nodes = list(store._nodes.values())
    assert len(nodes) > 1
    if coalesce:
        spans = {node.span for node in nodes}
        span, = spans
        ready = span.ready
        resident = [span.planes, span.boundaries]
    else:
        ready, = {n.ready for n in nodes}
        resident = [nodes[-1].summary]
        for node in nodes:
            if packed:
                resident.append(node.packed)
            else:
                resident.extend(v for layer in node.layers for v in layer.values())
    assert ready is not None
    assert not [event for _, event in waits if event is ready._event]

    with torch.cuda.stream(consumer):
        again = store.prefill(prompt, namespace="a")
        seen = {ptr for stream, ptr in uses if stream == consumer.cuda_stream}
        assert {t.untyped_storage().data_ptr() for t in resident} <= seen
        assert waits.count((consumer.cuda_stream, ready._event)) == 1
        assert all(event is not issued._ready._event for _, event in waits)
        uses.clear()
        borrowed = issued.acquire()
        assert waits.count((consumer.cuda_stream, issued._ready._event)) == 1
        required = [borrowed.logits, borrowed.cache.key_mask, borrowed.cache.next_position]
        required.extend(t for layer in borrowed.cache.kv.layers for t in layer.values())
        assert {t.untyped_storage().data_ptr() for t in required} <= {ptr for _, ptr in uses}
        torch.testing.assert_close(again.logits, borrowed.logits)
        torch.testing.assert_close(again.cache.kv.layers, borrowed.cache.kv.layers)
    with torch.cuda.stream(producer):
        store.clear(namespace="a")
        assert not store._features._ready


@cuda
def test_projected_reuse_across_streams_under_immediate_eviction(monkeypatch):
    items = [ProjectedInput.image(torch.tensor([i]), (1,)) for i in (2, 3, 4, 5)]
    store = ProjectionStore(8)
    encode = lambda batch: [i.pixels.float().view(1, 1).cuda() for i in batch]
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(first):
        store.project("user", items[:2], encode)
    waits, uses = _audit(monkeypatch)
    ready, = set(store._ready.values())
    original = {x.data_ptr() for x in store._entries.values()}
    with torch.cuda.stream(second):
        # The first two hits must remain readable after both have been
        # evicted during this same project() call.
        out = store.project("user", items, encode)
        assert waits.count((second.cuda_stream, ready._event)) == 1
        assert original <= {ptr for _, ptr in uses}
        assert store.info().evictions == 2
        assert set(store._ready) == set(store._entries)
        assert ready not in store._ready.values()
        torch.testing.assert_close(out.flatten(), torch.arange(2, 6, device="cuda").float())
    store.clear(None)
    assert not store._ready


@cuda
def test_trimmed_span_republishes_surviving_columns(monkeypatch):
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("smolvlm")).eval().cuda()
    tokens = torch.arange(1, 9, device="cuda")[None]
    stream_a, stream_b, stream_c = [torch.cuda.Stream() for _ in range(3)]
    for s in (stream_a, stream_b, stream_c):
        s.wait_stream(torch.cuda.current_stream())
    # Four logical edges per span, evict one edge without a full prefix read.
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=4 * 1280, coalesce_kv=True)
    with torch.cuda.stream(stream_a):
        store.prefill({"input_ids": tokens}, namespace="a")
    span, = {node.span for node in store._nodes.values()}
    initial = span.ready
    waits, _ = _audit(monkeypatch)
    with torch.cuda.stream(stream_b):
        store.prefill({"input_ids": tokens[:, :2]}, namespace="b")
    assert (stream_b.cuda_stream, initial._event) in waits
    assert span.ready is not initial and span.planes.size(3) == 6
    with torch.cuda.stream(stream_c):
        hit = store.prefill({"input_ids": tokens[:, :6]}, namespace="a")
        assert hit.usage.matched_tokens == (6,)
        assert (stream_c.cuda_stream, span.ready._event) in waits
        logits, cache = model.prefill(tokens[:, :6])
        torch.testing.assert_close(hit.logits, logits)
        torch.testing.assert_close(hit.cache.kv.layers, cache.kv.layers)
