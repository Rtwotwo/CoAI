"""Validate direct continuation through image changes and unaligned pages."""

import pytest
import torch

from coai.generation.decode_slots import _checked_planes
from coai.generation.paged_suffix import SuffixKV
from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.kv.paged_continuous import _prepare
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits
from coai.ops import PagedExtend
from coai.ops.attn import paged_scatter


BACKENDS = ["paged"] + (["paged_cuda"] if torch.cuda.is_available() and not torch.version.hip else [])


def _server(family="llama4", backend="paged", size=7, resident=True, batch=False):
    device = torch.device("cuda" if backend == "paged_cuda" else "cpu")
    model, items, _, _ = _prepare(family, 314, (128, 21, 17), 5, size, device)
    unit = kv_bytes_per_token(model)
    limits = ContinuousLimits(2048 * unit, max_active=8, resident_bytes=1024 * unit if resident else 0)
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=size,
                               share_prefix_pages=True, batch_shared_prefill=batch, direct_suffix=True)
    with torch.inference_mode():
        engine._arena._storage.fill_(torch.nan)
    return engine, items


def _submit(engine, name, row, limit=3, namespace="album"):
    engine.submit(name, row, namespace=namespace, max_new_tokens=limit, stop_token_ids=())


def _drain(engine):
    events = []
    while not engine.idle:
        batch = engine.step()
        assert batch
        events.extend(batch)
    return events


def _no_restore(*args, **kwargs):
    raise AssertionError("An in-place prefix read must not call the dense KV restore")


def _check_released(server):
    arena = server._arena
    assert not server.info().active_kv_bytes and not server.info().resident_bytes
    assert not (arena._pinned or arena._leases or arena._index or arena._keys or arena._readers)
    assert arena.leased_pages == 0 and len(set(arena._free)) == arena._next


def _physical(server, name):
    arena = server._arena
    slot = server._active[name].slot
    pages = arena._leases[slot.lease]
    columns = [page * arena.page_size + j for page in pages for j in range(arena.page_size)]
    return arena._storage[:, columns[:slot.length]].transpose(1, 2).unsqueeze(1)


def _check_events(model, prompt, events):
    """Use a complete causal pass with no reusable cache as the token oracle."""
    device = model.embedding.weight.device
    inputs = {k: v.to(device) for k, v in prompt.items()}
    tokens = torch.tensor([[e.token_id for e in events]], device=device)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], tokens[:, :-1]], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
    logits = model(**inputs)[0, -len(events):].float().clone()
    logits[:, list(model.config.media_ids)] = -torch.inf
    scores, ids = logits.log_softmax(-1).max(-1)
    torch.testing.assert_close(ids, tokens[0])
    torch.testing.assert_close(scores, scores.new_tensor([e.logprob for e in events]), atol=3e-5, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@torch.no_grad()
def test_new_image_edited_suffix_and_hot_replay(family, backend, monkeypatch):
    engine, items = _server(family, backend)
    model = engine.model
    image, q = items[0]
    second = items[1][0]
    one = [image, q[:29]]
    both = [*one, second, q[31:52]]
    # Each edit changes an earlier branch. The last two should still be
    # reusable after all their original readers have retired.
    rows = [one, [image, q[:23] + [47, 52, 44]], both,
            [*one, second.flip(-1), q[31:52]], [*both[:-1], q[31:49] + [52, 51]],
            one, both]
    raw = encode_prompts(model.config, rows)
    device = model.embedding.weight.device
    monkeypatch.setattr(engine._arena, "_restore", _no_restore)
    events, first = [], []
    for i, row in enumerate(rows):
        name = str(i)
        _submit(engine, name, row)
        batch = engine.step()
        events.extend(batch)
        current = batch[-1]
        assert current.request_id == name
        first.append(current)
        prompt = {k: v.to(device) for k, v in raw[i].items()}
        _, expected = model.prefill(**prompt)
        slot = engine._active[name].slot
        torch.testing.assert_close(slot.cursor, expected.next_position)
        torch.testing.assert_close(_physical(engine, name), torch.stack(_checked_planes(expected, 1)),
                                   atol=3e-5, rtol=3e-5)
        assert engine.last_step.prefill_tokens == slot.length - current.matched_tokens
    events.extend(_drain(engine))
    pages = engine.page_info()
    assert pages.cold_forwards == 1 and pages.full_hits == 2
    assert pages.partial_hits == pages.direct_hits == 4 and pages.restored_columns == 0
    assert pages.direct_columns == sum(e.prompt_tokens - e.matched_tokens for e in first[1:5])
    assert all(0 < e.matched_tokens < e.prompt_tokens for e in first[1:5])
    assert all(e.matched_tokens == e.prompt_tokens for e in first[-2:])
    for i, prompt in enumerate(raw):
        emitted = [e for e in events if e.request_id == str(i)]
        assert [e.index for e in emitted] == [0, 1, 2]
        _check_events(model, prompt, emitted)
    engine.clear_namespace("album")
    _check_released(engine)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("batch", [False, True])
@torch.no_grad()
def test_live_parent_private_writers_and_text_only_fast_path(backend, batch, monkeypatch):
    engine, rows = _server("qwen3_vl", backend, batch=batch, resident=False)
    image, question = rows[0]
    original = [image, question[:73]]
    edited = [image, question[:68] + [40, 41, 42, 43]]
    _submit(engine, "a", original, limit=6)
    _submit(engine, "sibling", rows[1], limit=5)
    engine.step()
    assert engine.page_info().cold_batches == int(batch)
    original_kv = _physical(engine, "a").clone()
    _submit(engine, "child", edited)
    # Submission has already validated all media. The forward must now
    # avoid re-planning the image or building a dense prefix snapshot.
    with monkeypatch.context() as patch:
        patch.setattr(engine.model, "plan_prefix", _no_restore)
        patch.setattr(engine._arena, "_restore", _no_restore)
        first = engine.step()
    event = first[-1]
    assert event.request_id == "child" and event.matched_tokens > 0
    assert engine.page_info().direct_hits == 1
    prefix = _physical(engine, "a")[:, :, :, :original_kv.size(3)]
    torch.testing.assert_close(prefix, original_kv, atol=0, rtol=0)
    assert engine.cancel("a")
    emitted = [event] + [e for e in _drain(engine) if e.request_id == "child"]
    raw, = encode_prompts(engine.model.config, [edited])
    _check_events(engine.model, raw, emitted)
    _check_released(engine)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("failure", ["read", "write"])
def test_exception_leaves_parent_pinned_and_retries_only_provisional_work(backend, failure, monkeypatch):
    server, _ = _server(backend=backend, resident=False)
    _submit(server, "reader", [[39] * 50], limit=6)
    server.step()
    _submit(server, "new", [[39] * 43 + [48] * 17])
    arena = server._arena
    pages = dict(arena._readers)
    old_keys = dict(arena._keys)
    target, attr = (PagedExtend, "attend") if failure == "read" else (paged_scatter, "scatter_prompt_pages")
    original = getattr(target, attr)

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise MemoryError("injected after native operation")

    with monkeypatch.context() as patch:
        patch.setattr(target, attr, fail)
        with pytest.raises(AdmissionError) as caught:
            server.step()
    assert [(v.request_id, v.index) for v in caught.value.events] == [("reader", 1)]
    assert caught.value.request_ids == ("new",)
    assert arena._readers == pages and arena._keys == old_keys
    assert len(arena._leases) == 1 and server.info().waiting == 1
    retry = server.step()
    assert [(v.request_id, v.index) for v in retry] == [("reader", 2), ("new", 0)]
    assert retry[1].matched_tokens == 42
    _drain(server)
    _check_released(server)


def test_suffix_scatter_trims_recomputed_overlap_and_skips_existing_pages():
    x = torch.arange(13, dtype=torch.float32).view(1, 1, 13, 1)
    suffix = SuffixKV(7, (x, x))
    planes, lengths, targets = suffix.writable([4, 2, 3, 1, 7], [2, 4], 20, 4)
    assert lengths == (12,) and targets == ((3, -1, 7),)
    torch.testing.assert_close(planes[0], x[:, :, 1:])
    with pytest.raises(RuntimeError, match="borrowed"):
        suffix.writable([4, 2, 3, 1, 7], [1], 20, 4)


def test_direct_requires_explicit_page_sharing_and_rebind_clears_counters():
    engine, _ = _server(size=4)
    for share, val in ((False, True), (True, "yes"), (True, 1), (True, None)):
        with pytest.raises(ValueError, match="direct_suffix"):
            ContinuousBatcher(engine.model, engine.limits, decode_backend="paged",
                              share_prefix_pages=share, direct_suffix=val)
    for i, ns in enumerate(("left", "right", "right")):
        _submit(engine, str(i), [[46] * 16 + [51 + i]], limit=1, namespace=ns)
        event, = engine.step()
        assert event.matched_tokens == (16 if i == 2 else 0)
    assert engine.page_info().direct_hits == 1
    engine.reset()
    assert engine.page_info().direct_hits == engine.page_info().direct_columns == 0
    _check_released(engine)
