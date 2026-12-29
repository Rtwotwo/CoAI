"""Cross-request page ownership, eviction, partial media hits and rollback."""

from collections import Counter

import pytest
import torch

from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.kv.prefill_benchmark import _workload
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits, SharedPageInfo


BACKENDS = ["paged"] + (["paged_cuda"] if torch.cuda.is_available() and not torch.version.hip else [])


def _model(backend="paged", family="llama4"):
    model, rows = _workload(family, 314, (41,))
    if backend == "paged_cuda":
        model.cuda()
    return model, rows[0]


def _engine(model, *, size=4, pages=12, resident=0, backend="paged", shared=True):
    unit = kv_bytes_per_token(model) * size
    limits = ContinuousLimits(max_kv_bytes=pages * unit, max_active=8, resident_bytes=resident * unit)
    return ContinuousBatcher(model, limits, decode_backend=backend, page_size=size, share_prefix_pages=shared)


def _queue(server, name, row=None, *, n=9, limit=3, ns="demo"):
    if row is None:
        row = [[41] * n]
    server.submit(name, row, namespace=ns, max_new_tokens=limit, stop_token_ids=())


def _audit(server):
    """Account for every address, including unallocated IDs and idle pages."""
    info = server.info()
    counts = server.page_info()
    assert isinstance(counts, SharedPageInfo)
    arena = server._arena
    assert len(arena._leases) == info.active == len(arena._readonly)
    assert arena._leases.keys() == arena._pinned.keys()
    assert set(arena._leases) == {v.slot.lease for v in server._active.values()}
    references = Counter(p for pages in arena._leases.values() for p in pages)
    assert references == arena._readers
    active, idle, free = set(references), set(arena._idle), set(arena._free)
    assert len(free) == len(arena._free)
    assert not active & idle and not active & free and not idle & free
    assert active | idle | free == set(range(arena._next))
    assert counts.active_pages == len(active)
    assert counts.logical_pages == sum(references.values())
    assert counts.borrowed_pages == counts.logical_pages - len(active)
    assert counts.idle_pages == len(idle)
    assert counts.capacity_pages == arena.num_pages
    assert arena.leased_pages == len(active) + len(idle)
    assert info.used_kv_bytes <= info.active_kv_bytes == len(active) * arena.page_bytes
    assert info.resident_bytes == len(idle) * arena.page_bytes <= server.limits.resident_bytes
    assert info.resident_bytes + info.active_kv_bytes <= server.pool_bytes
    assert set(arena._keys) <= active | idle
    assert set(arena._keys) == {page for entry in arena._index.values() for page in entry.pages}
    for page, key in arena._keys.items():
        assert page in arena._index[key].pages
    for lease, pages in arena._leases.items():
        assert len(set(pages)) == len(pages)
        assert all(references[p] == 1 for p in pages[arena._readonly[lease]:])
    return counts


def _drain(server):
    events = []
    while not server.idle:
        events.extend(server.step())
        if server._shared:
            _audit(server)
    return events


def test_require_explicit_paged_backend():
    model, _ = _model()
    cfg = ContinuousLimits(2 << 20)
    for bad in (True, 1, None, "true"):
        with pytest.raises(ValueError, match="share_prefix_pages"):
            ContinuousBatcher(model, cfg, share_prefix_pages=bad)
    with pytest.raises(RuntimeError, match="share_prefix_pages"):
        ContinuousBatcher(model, cfg).page_info()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("width", [8, 9])
def test_capacity_uses_physical_pages_and_terminal_fragment_stays_private(backend, width):
    model, _ = _model(backend)
    server = _engine(model, pages=5, resident=3, backend=backend)
    for name in "abcd":
        _queue(server, name, n=width)
    first = server.step()
    assert [e.request_id for e in first] == list("abc")
    assert [e.matched_tokens for e in first] == [0, width, width]
    counts = _audit(server)
    assert counts.cold_forwards == 1 and counts.full_hits == 2
    assert counts.logical_pages == 9 and counts.active_pages == 5 and counts.borrowed_pages == 4
    assert counts.copied_columns == width + 2 * (width % 4)
    assert server.info().waiting == 1
    arena = server._arena
    pages = list(arena._leases.values())
    assert all(p[:2] == pages[0][:2] for p in pages)
    assert len({p[2] for p in pages}) == 3
    prefix = arena._storage[:, :8].clone()
    assert server.cancel("a")
    assert _audit(server).active_pages == 4
    second = server.step()
    assert [e.request_id for e in second] == list("bcd")
    assert second[-1].matched_tokens == width
    assert second[-1].token_id == first[0].token_id
    _drain(server)
    assert _audit(server).idle_pages == (width + 3) // 4
    torch.testing.assert_close(arena._storage[:, :8], prefix, rtol=0, atol=0)
    previous = server.page_info()
    _queue(server, "idle", n=width)
    assert server.step()[0].matched_tokens == width
    assert server.last_step.prefill_tokens == 0
    current = _audit(server)
    assert current.copied_columns == previous.copied_columns
    assert current.restored_columns == 0
    assert server.clear_namespace("demo") == 1
    assert not _audit(server).idle_pages and not arena._index


def test_host_lookup_skips_repeated_uploads_and_releases_plans(monkeypatch):
    model, (image, question) = _model()
    server = _engine(model, pages=128, size=7)
    original = model.plan_prefix
    calls = []

    def track(prompt, size):
        calls.append(size)
        return original(prompt, size)

    monkeypatch.setattr(model, "plan_prefix", track)
    _queue(server, "first", [image, question])
    _queue(server, "second", [image.clone(), question.copy()])
    assert len(calls) == 1
    server.step()
    _queue(server, "third", [image, question])
    assert len(calls) == 1
    _queue(server, "different", [image.flip(-1), question])
    _queue(server, "isolated", [image, question], ns="other")
    assert len(calls) == 3
    assert server.cancel("different")
    assert server.clear_namespace("other") == 1
    # Cancel both source leases before the next step. The plan is still
    # valid for the queued request but the backing pages have been freed.
    assert server.cancel("first") and server.cancel("second")
    assert not _audit(server).active_pages
    assert server.step()[0].matched_tokens == 0
    _drain(server)
    assert not server._arena._plans


def test_lru_keeps_a_usable_head_and_never_evicts_pinned_pages():
    model, _ = _model()
    server = _engine(model, pages=6, resident=2)
    _queue(server, "x", n=11, limit=1)
    server.step()
    assert _audit(server).idle_pages == 2
    assert server.page_info().evictions == 1
    _queue(server, "x2", n=11, limit=2)
    assert server.step()[0].matched_tokens == 8
    _queue(server, "other", ns="outside", n=11, limit=6)
    events = server.step()
    assert events[-1].matched_tokens == 0
    assert _audit(server).active_pages == 4
    _queue(server, "wait", n=11, limit=2)
    server.step()
    assert server.info().waiting == 1
    assert server.clear_namespace("demo") == 1
    assert _audit(server).active_pages == 4
    _queue(server, "pinned", ns="outside", n=11, limit=4)
    assert server.step()[-1].matched_tokens == 11
    assert _audit(server).active_pages == 6
    _drain(server)
    server.reset()
    assert not _audit(server).idle_pages
    assert not server.page_info().full_hits and not server._arena._index


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_same_pixels_partial_suffix_changed_image_and_replay_match_full_forward(family, backend):
    model, (image, question) = _model(backend, family)
    server = _engine(model, size=7, pages=128, resident=48, backend=backend)
    edited = question[:-1] + [50 if question[-1] != 50 else 51]
    rows = [[image, question], [image.clone(), question], [image, edited], [image.flip(-1), question]]
    for index, row in enumerate(rows):
        _queue(server, str(index), row)
    events = list(server.step())
    assert events[1].matched_tokens == events[0].prompt_tokens
    assert 0 < events[2].matched_tokens < events[2].prompt_tokens
    assert events[3].matched_tokens == 0
    info = _audit(server)
    assert info.cold_forwards == 2 and info.full_hits == info.partial_hits == 1
    assert info.restored_columns == events[2].matched_tokens
    assert info.borrowed_pages >= events[0].prompt_tokens // 7
    assert server.cancel("0")
    _queue(server, "4", rows[0])
    rows.append(rows[0])
    events.extend(_drain(server))
    assert next(e for e in events if e.request_id == "4").matched_tokens == events[0].prompt_tokens
    _queue(server, "5", rows[0], ns="foreign")
    rows.append(rows[0])
    foreign = _drain(server)
    assert foreign[0].matched_tokens == 0
    events.extend(foreign)
    # Compare to a separate causal forward with no KV or prefix cache.
    device = model.embedding.weight.device
    with torch.no_grad():
        for index, raw in enumerate(encode_prompts(model.config, rows)):
            emitted = [e for e in events if e.request_id == str(index)]
            tokens = torch.tensor([[e.token_id for e in emitted]], device=device)
            prompt = {name: t.to(device) for name, t in raw.items()}
            prompt["input_ids"] = torch.cat((prompt["input_ids"], tokens[:, :-1]), dim=1)
            prompt["attention_mask"] = torch.ones_like(prompt["input_ids"], dtype=torch.bool)
            logits = model(**prompt)[0, -len(emitted):].float().clone()
            logits[:, list(model.config.media_ids)] = -torch.inf
            scores, ids = logits.log_softmax(-1).max(-1)
            torch.testing.assert_close(ids, tokens[0])
            torch.testing.assert_close(scores, scores.new_tensor([e.logprob for e in emitted]),
                                       atol=3e-5, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rollback_after_pinning_provisional_duplicates(backend, monkeypatch):
    model, _ = _model(backend)
    server = _engine(model, backend=backend, pages=9, resident=3)
    _queue(server, "base", limit=5)
    server.step()
    before = _audit(server)
    _queue(server, "alias")
    _queue(server, "new", [[56] * 9])
    arena = server._arena
    issue = arena.issue

    def fail_after_publish(*args, **kwargs):
        result = issue(*args, **kwargs)
        if len(arena._leases) == 3:
            raise MemoryError("after capture")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(arena, "issue", fail_after_publish)
        with pytest.raises(AdmissionError) as exc:
            server.step()
    assert [e.index for e in exc.value.events] == [1]
    assert exc.value.request_ids == ("alias", "new")
    assert _audit(server).active_pages == before.active_pages
    assert server.info().waiting == 2
    retry = server.step()
    assert [e.index for e in retry] == [2, 0, 0]
    assert [e.matched_tokens for e in retry[1:]] == [9, 0]
    _drain(server)


def test_failure_during_device_copy_does_not_publish_new_lease(monkeypatch):
    model, _ = _model()
    server = _engine(model, pages=3)
    _queue(server, "a")
    with monkeypatch.context() as patch:
        def fail(*args):
            raise MemoryError("injected allocation error")

        patch.setattr(server._arena, "_copy_prompt", fail)
        with pytest.raises(AdmissionError):
            server.step()
    assert server.info().waiting == 1 and not _audit(server).active_pages
    assert not server._arena._index
    _drain(server)
    assert not server._arena._index
