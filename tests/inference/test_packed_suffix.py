"""Check packed multimodal prefill against the native single-request model."""

import pytest
import torch

from coai.generation.decode_slots import _checked_planes
from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.kv.paged_continuous import _prepare
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits
from coai.ops.attn import PagedExtend, paged_scatter


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = ["paged"] + (["paged_cuda"] if CUDA else [])


def _engine(family="llama4", backend="paged", *, budget=256, pages=512, idle=0, size=7, cold=False):
    device = torch.device("cuda" if backend == "paged_cuda" else "cpu")
    model, source, _, _ = _prepare(family, 314, (128, 21, 17), 6, size, device)
    unit = kv_bytes_per_token(model) * size
    limits = ContinuousLimits(pages * unit, max_active=8, max_prefill_tokens=budget,
                              resident_bytes=idle * unit)
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=size,
                               share_prefix_pages=True, direct_suffix=True,
                               batch_shared_prefill=cold, batch_suffix=True)
    with torch.inference_mode():
        engine._arena._storage.fill_(torch.nan)
    return engine, source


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


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("backend", BACKENDS)
@torch.no_grad()
def test_mixed_origins_image_edits_and_duplicate_share_one_forward(family, backend, monkeypatch):
    engine, source = _engine(family, backend, budget=320, cold=True)
    model = engine.model
    a, b = source[0][0], source[1][0]
    _queue(engine, "a", [a, [44] * 67 + [50] * 8], 6)
    _queue(engine, "b", [b, [45] * 83 + [51] * 9], 6)
    assert len(engine.step()) == 2
    originals = {name: _kv(engine, name) for name in ("a", "b")}
    first = [a, [44] * 67 + [52]]
    rows = [first, [a, [44] * 67 + [53], b, [43] * 7], first,
            [b, [45] * 83 + [54] * 23, a, [35] * 4], [a, [44] * 67 + [55] * 18]]
    prompts = encode_prompts(model.config, rows)
    for i, row in enumerate(rows):
        _queue(engine, str(i), row)
    # A pessimistic sum-of-prompts gate would split this admission.
    assert sum(p["input_ids"].size(1) for p in prompts) > engine.limits.max_prefill_tokens
    before = engine.page_info()
    calls, writes = [], []
    attend = PagedExtend.attend
    scatter = paged_scatter.scatter_prompt_pages

    def observe(self, layer, query, *args, **kwargs):
        calls.append((layer, query.size(0), query.size(2)))
        return attend(self, layer, query, *args, **kwargs)

    def record(*args, **kwargs):
        writes.append(kwargs["source_offsets"])
        return scatter(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(PagedExtend, "attend", observe)
        patch.setattr(paged_scatter, "scatter_prompt_pages", record)
        events = list(engine.step())
    child = events[2:]
    assert [e.request_id for e in child] == list(map(str, range(5)))
    assert child[2].matched_tokens == child[2].prompt_tokens
    assert child[0].token_id == child[2].token_id and child[0].matched_tokens < child[0].prompt_tokens
    assert len({e.matched_tokens for e in child if e.request_id != "2"}) > 1
    columns = sum(e.prompt_tokens - e.matched_tokens for e in child)
    assert engine.last_step.prefill_strategy == "packed_suffix"
    assert columns == engine.last_step.prefill_tokens <= engine.limits.max_prefill_tokens
    assert calls == [(i, 1, columns) for i in range(model.config.text_config.num_hidden_layers)]
    assert len(writes) == 1 and len(writes[0]) == 4
    pages = engine.page_info()
    assert pages.suffix_batches == 1 and pages.suffix_rows == pages.direct_hits == 4
    assert pages.padding_columns == before.padding_columns and not pages.restored_columns
    assert pages.full_hits == 1 and pages.direct_columns == columns
    for name, value in originals.items():
        torch.testing.assert_close(_kv(engine, name)[:, :, :, :value.size(3)], value, atol=0, rtol=0)
        assert engine.cancel(name)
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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("failure", ["attend", "scatter", "publish"])
def test_retry_after_partial_write_or_publication(backend, failure, monkeypatch):
    engine, _ = _engine(backend=backend, size=4, budget=64, pages=22)
    _queue(engine, "parent", [[44] * 56 + [49]], 6)
    engine.step()
    arena = engine._arena
    for i, size in enumerate((1, 5, 8)):
        _queue(engine, str(i), [[44] * 56 + [50 + i] * size])
    readers = dict(arena._readers)
    keys = dict(arena._keys)
    old = _kv(engine, "parent")
    target, attr = {"attend": (PagedExtend, "attend"), "scatter": (paged_scatter, "scatter_prompt_pages"),
                    "publish": (arena, "_publish")}[failure]
    original = getattr(target, attr)
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        value = original(*args, **kwargs)
        calls += 1
        if failure != "publish" or calls == 2:
            raise MemoryError("injected after effect")
        return value

    with monkeypatch.context() as patch:
        patch.setattr(target, attr, fail)
        with pytest.raises(AdmissionError) as caught:
            engine.step()
    assert isinstance(caught.value.__cause__, MemoryError)
    assert caught.value.request_ids == ("0", "1", "2")
    assert [(e.request_id, e.index) for e in caught.value.events] == [("parent", 1)]
    assert arena._readers == readers and arena._keys == keys
    assert len(arena._leases) == 1 and engine.info().waiting == 3
    assert engine.page_info().suffix_batches == 0
    torch.testing.assert_close(_kv(engine, "parent")[:, :, :, :57], old, atol=0, rtol=0)
    events = engine.step()
    assert [(e.request_id, e.index) for e in events] == [("parent", 2), ("0", 0), ("1", 0), ("2", 0)]
    assert engine.last_step.prefill_tokens == 14 and engine.page_info().suffix_rows == 3
    _finish(engine)
    _released(engine)


def test_new_page_dependency_defers_lookup_until_its_parent_is_published():
    engine, _ = _engine(size=4)
    head = [40] * 24
    _queue(engine, "root", [head + [41]], 6)
    engine.step()
    ancestor = head + [45] * 12
    for key, row in (("first", ancestor), ("next", ancestor + [49]), ("other", head + [44])):
        _queue(engine, key, [row])
    batch = engine.step()
    assert [e.matched_tokens for e in batch[1:]] == [24, 36, 24]
    # The last two lookups see the just-published branch. The second row
    # would receive only a 24-token match if evaluated alongside the first.
    assert engine.page_info().suffix_rows == 2
    assert engine.last_step.prefill_tokens == 14
    _finish(engine)
    _released(engine)


def test_fifo_budget_namespace_isolation_and_reset():
    engine, _ = _engine(budget=40, size=4, idle=30)
    _queue(engine, "warm", [[40] * 8 + [41]], 1)
    engine.step()
    for i in range(3):
        _queue(engine, str(i), [[40] * 8 + [50 + i] * 18], 1)
    _queue(engine, "external", [[40] * 8 + [51] * 18], 1, namespace="other")
    assert [e.request_id for e in engine.step()] == ["0", "1"]
    assert engine.last_step.prefill_tokens == 36
    assert engine.page_info().suffix_batches == 1 and engine.page_info().suffix_rows == 2
    assert [e.request_id for e in engine.step()] == ["2"]
    external, = engine.step()
    assert external.matched_tokens == 0 and engine.idle
    engine.reset()
    assert engine.page_info().suffix_batches == engine.page_info().suffix_rows == 0
    _released(engine)


@pytest.mark.parametrize("limit, batches, rows", [(4, 0, 0), (10, 2, 4), (18, 2, 5), (25, 1, 5)])
def test_per_forward_limit_preserves_singleton_and_fifo_order(limit, batches, rows):
    template, _ = _engine(size=4)
    engine = ContinuousBatcher(template.model, template.limits, decode_backend="paged", page_size=4,
                               share_prefix_pages=True, direct_suffix=True, batch_suffix=True,
                               max_packed_suffix_tokens=limit)
    _queue(engine, "parent", [[44] * 24 + [49]])
    engine.step()
    for i in range(5):
        _queue(engine, str(i), [[44] * 24 + [50 + i] * 5])
    batch = engine.step()
    assert [e.request_id for e in batch] == ["parent", "0", "1", "2", "3", "4"]
    assert engine.page_info().suffix_batches == batches and engine.page_info().suffix_rows == rows
    assert engine.last_step.prefill_tokens == 25
    _finish(engine)
    _released(engine)


def test_packed_policy_requires_explicit_direct_prefix_reads():
    engine, _ = _engine()
    for enabled, limit in ((False, 1), (True, 0), (True, -2), (True, True), (True, 1.0)):
        with pytest.raises(ValueError, match="max_packed_suffix_tokens"):
            ContinuousBatcher(engine.model, engine.limits, decode_backend="paged", share_prefix_pages=True,
                              direct_suffix=True, batch_suffix=enabled, max_packed_suffix_tokens=limit)
    for direct, value in ((False, True), (True, 1), (True, None), (True, "yes")):
        with pytest.raises(ValueError, match="batch_suffix"):
            ContinuousBatcher(engine.model, engine.limits, decode_backend="paged",
                              share_prefix_pages=True, direct_suffix=direct, batch_suffix=value)


@pytest.mark.skipif(not CUDA, reason="Requires NVIDIA BF16 precision guard")
def test_bfloat16_llama4_keeps_singleton_shape():
    engine, _ = _engine(backend="paged_cuda", size=4)
    engine.model.bfloat16()
    engine.reset()
    for key, value in (("warm", 41), ("one", 42), ("two", 43)):
        _queue(engine, key, [[40] * 16 + [value]], 1 if key != "warm" else 4)
        if key == "warm":
            engine.step()
    events = engine.step()
    assert all(e.matched_tokens == 16 for e in events[1:])
    assert engine.page_info().suffix_batches == 0 and engine.page_info().direct_hits == 2
    _finish(engine)
    _released(engine)
