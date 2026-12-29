"""End-to-end admission tests for shared KV with independent cold forwards."""

from dataclasses import replace

import pytest
import torch

from coai.generation.decode_slots import _checked_planes
from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from coai.harness.kv.paged_continuous import _prepare
from coai.harness.kv.prefill_benchmark import _workload
from coai.inference import AdmissionError, ContinuousBatcher, ContinuousLimits


BACKENDS = ["paged"] + (["paged_cuda"] if torch.cuda.is_available() and not torch.version.hip else [])


def _queue(engine, name, row, limit=4):
    engine.submit(name, row, namespace="test", max_new_tokens=limit, stop_token_ids=())


def _drain(engine):
    events = []
    while not engine.idle:
        step = engine.step()
        assert step
        events.extend(step)
    return events


def _empty(engine):
    arena = engine._arena
    assert not (arena._leases or arena._readonly or arena._pinned)
    assert not (arena._index or arena._keys or arena._readers or arena._idle)
    assert not arena.leased_pages and len(set(arena._free)) == arena._next
    assert not engine.info().active_kv_bytes and not engine.info().resident_bytes


def _text(*, backend="paged", budget=64, pages=24, resident=0):
    model, _ = _workload("llama4", 314, (12,))
    if backend == "paged_cuda":
        model.cuda()
    size = 4
    unit = kv_bytes_per_token(model) * size
    cfg = ContinuousLimits(max_kv_bytes=pages * unit, resident_bytes=resident * unit,
                           max_prefill_tokens=budget, max_active=8)
    return ContinuousBatcher(model, cfg, decode_backend=backend, page_size=size,
                             share_prefix_pages=True, batch_shared_prefill=True)


@torch.no_grad()
def _compare_prompt(engine, key, prompt):
    """Compare every plane in physical page order to a standalone model call."""
    arena = engine._arena
    slot = engine._active[key].slot
    pages = arena._leases[slot.lease]
    offsets = [page * arena.page_size + j for page in pages for j in range(arena.page_size)]
    physical = arena._storage[:, offsets[:slot.length]].transpose(1, 2).unsqueeze(1)
    device = physical.device
    _, expected = engine.model.prefill(**{name: t.to(device) for name, t in prompt.items()})
    assert slot.length == expected.length
    torch.testing.assert_close(slot.cursor, expected.next_position)
    torch.testing.assert_close(physical, torch.stack(_checked_planes(expected, 1)), atol=3e-5, rtol=3e-5)
    assert torch.isnan(arena._storage[:, offsets[slot.length:]]).all()


@torch.no_grad()
def _oracle(model, rows, events):
    """Recompute each emitted distribution without borrowing any prefix."""
    device = model.embedding.weight.device
    for key, raw in zip(rows, encode_prompts(model.config, list(rows.values())), strict=True):
        row = [e for e in events if e.request_id == key]
        assert len(row) == (1 if key == "a" else 4)
        prompt = {name: t.to(device) for name, t in raw.items()}
        ids = torch.tensor([[e.token_id for e in row]], device=device)
        prompt["input_ids"] = torch.cat((prompt["input_ids"], ids[:, :-1]), 1)
        prompt["attention_mask"] = torch.ones_like(prompt["input_ids"], dtype=torch.bool)
        logits = model(**prompt)[0, -len(row):].float().clone()
        logits[:, list(model.config.media_ids)] = -torch.inf
        scores, tokens = logits.log_softmax(-1).max(-1)
        torch.testing.assert_close(tokens, ids[0])
        torch.testing.assert_close(scores, scores.new_tensor([e.logprob for e in row]), atol=3e-5, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_ragged_kv_visibility_cancel_and_partial_extension(family, backend):
    device = torch.device("cuda" if backend == "paged_cuda" else "cpu")
    model, rows, widths, limits = _prepare(family, 314, (12, 21, 17), 4, 7, device)
    limits = replace(limits, max_active=6, max_waiting=6, max_prefill_tokens=6 * max(widths),
                     max_kv_bytes=limits.max_kv_bytes * 4, resident_bytes=limits.max_kv_bytes * 2)
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=7,
                               share_prefix_pages=True, batch_shared_prefill=True)
    with torch.inference_mode():
        engine._arena._storage.fill_(torch.nan)
    # A concurrent duplicate in the middle must not split the three leaders.
    prompts = {"a": rows[0], "b": rows[0], "c": rows[1], "d": rows[2], "e": rows[1]}
    for key, row in prompts.items():
        _queue(engine, key, row)
    events = list(engine.step())
    assert [e.request_id for e in events] == list(prompts)
    assert [e.matched_tokens for e in events] == [0, widths[0], 0, 0, widths[1]]
    state = engine.page_info()
    assert state.cold_batches == state.cold_forwards == 1 and state.batched_rows == 3
    assert state.full_hits == 2 and state.partial_hits == 0
    assert state.padding_columns == 3 * max(widths) - sum(widths)
    assert engine.last_step.prefill_tokens == 3 * max(widths)
    assert engine.last_step.prefill_strategy == "shared_prefill"
    for key, prompt in zip(prompts, encode_prompts(model.config, list(prompts.values())), strict=True):
        _compare_prompt(engine, key, prompt)
    assert engine.cancel("a")
    original = rows[0][1]
    prompts["edited"] = [rows[0][0], original[:-1] + [50 if original[-1] != 50 else 51]]
    _queue(engine, "edited", prompts["edited"])
    events.extend(_drain(engine))
    suffix = next(e for e in events if e.request_id == "edited")
    assert 0 < suffix.matched_tokens < suffix.prompt_tokens
    assert engine.page_info().restored_columns == suffix.matched_tokens
    engine.clear_namespace("test")
    _empty(engine)
    _oracle(model, prompts, events)


def test_reject_invalid_policy_combination_and_non_boolean():
    model, _ = _workload("llama4", 314, (12,))
    for backend, share, flag in (("packed", False, True), ("paged", False, True),
                                 ("paged", True, 1), ("paged", True, "yes")):
        with pytest.raises(ValueError, match="batch_shared_prefill"):
            ContinuousBatcher(model, ContinuousLimits(2 << 20), decode_backend=backend,
                              share_prefix_pages=share, batch_shared_prefill=flag)


@pytest.mark.parametrize("budget,batches,columns,padding", [
    (22, 0, 22, 0), (23, 1, 23, 1), (30, 1, 23, 1), (33, 1, 33, 11),
])
def test_group_never_spends_a_later_requests_budget(budget, batches, columns, padding):
    server = _text(budget=budget)
    for k, n in enumerate((5, 6, 11)):
        _queue(server, str(k), [[41 + k] * n])
    assert len(server.step()) == 3
    assert server.page_info().cold_batches == batches
    assert server.page_info().padding_columns == padding
    assert server.last_step.prefill_tokens == columns <= budget
    _drain(server)
    _empty(server)


def test_one_token_duplicate_releases_only_after_cold_capture():
    server = _text(pages=5, budget=21)
    for key, token in zip("abc", (41, 42, 41), strict=True):
        _queue(server, key, [[token] * 7], limit=1)
    events = server.step()
    assert [v.matched_tokens for v in events] == [0, 0, 7]
    assert events[0].token_id == events[2].token_id
    assert server.page_info().batched_rows == 2 and server.idle
    _empty(server)


def test_reuse_savings_can_pay_for_padding_without_raising_the_limit():
    server = _text(budget=21, resident=4)
    _queue(server, "seed", [[49] * 8], limit=1)
    server.step()
    for key, token, length in (("hit", 49, 8), ("short", 50, 4), ("long", 51, 9)):
        _queue(server, key, [[token] * length])
    first = server.step()
    assert [e.matched_tokens for e in first] == [8, 0, 0]
    assert server.page_info().cold_batches == 1
    assert server.page_info().padding_columns == 5
    assert server.last_step.prefill_tokens == 18
    _drain(server)
    server.clear_namespace("test")
    _empty(server)


def test_dense_canvas_cannot_exceed_page_pool_even_when_token_limit_is_loose():
    server = _text(pages=4, budget=128)
    _queue(server, "short", [[42]], limit=1)
    _queue(server, "long", [[53] * 12], limit=1)
    assert len(server.step()) == 2
    assert server.page_info().cold_batches == 0
    assert server.last_step.prefill_tokens == 13
    _empty(server)


@pytest.mark.skipif("paged_cuda" not in BACKENDS, reason="NVIDIA CUDA required")
def test_llama4_bfloat16_single_row_precision_guard():
    model, rows = _workload("llama4", 314, (7, 9, 13))
    model.to(device="cuda", dtype=torch.bfloat16)
    engine = ContinuousBatcher(model, ContinuousLimits(2 << 20), decode_backend="paged_cuda",
                               share_prefix_pages=True, batch_shared_prefill=True)
    for i, row in enumerate(rows):
        _queue(engine, str(i), row)
    _queue(engine, "duplicate", rows[0])
    assert len(engine.step()) == 4
    pages = engine.page_info()
    assert pages.cold_forwards == 3 and pages.cold_batches == pages.batched_rows == 0
    assert pages.full_hits == 1
    _drain(engine)
    _empty(engine)


def test_shared_initial_page_preserves_in_group_suffix_reuse():
    server = _text()
    for key, seq in zip("abcd", ([31] * 9, [32] * 9, [31] * 8 + [52], [32] * 9), strict=True):
        _queue(server, key, [seq])
    first = server.step()
    assert [v.matched_tokens for v in first] == [0, 0, 8, 9]
    assert server.page_info().batched_rows == 2
    assert server.last_step.prefill_tokens == 19
    _drain(server)
    _empty(server)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ["_scatter", "_publish"])
def test_partial_device_write_or_publication_discards_only_provisional_pages(backend, where, monkeypatch):
    server = _text(backend=backend, pages=10)
    _queue(server, "old", [[51] * 9], limit=5)
    server.step()
    before = server.info()
    arena = server._arena
    survivor = set(arena._readers)
    old_keys = dict(arena._keys)
    _queue(server, "left", [[52] * 9])
    _queue(server, "right", [[53] * 9])
    original = getattr(arena, where)

    def injected(*args):
        original(*args)
        raise MemoryError("after device writes or first provisional publication")

    with monkeypatch.context() as patch:
        patch.setattr(arena, where, injected)
        with pytest.raises(AdmissionError) as caught:
            server.step()
    assert [(event.request_id, event.index) for event in caught.value.events] == [("old", 1)]
    assert caught.value.request_ids == ("left", "right")
    assert set(arena._readers) == survivor and arena._keys == old_keys
    assert server.info().waiting == 2 and server.info().active_kv_bytes == before.active_kv_bytes
    retry = server.step()
    assert [e.index for e in retry] == [2, 0, 0]
    assert [e.matched_tokens for e in retry] == [0, 0, 0]
    _drain(server)
    _empty(server)
