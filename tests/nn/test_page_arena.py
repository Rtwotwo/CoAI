"""Lifetime, copy accounting and capacity invariants of private KV arenas."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from coai.harness import MultimodalHarness
from coai.harness.kv.branch_benchmark import _workload
from coai.nn.branch_pages import BranchArena, PageHistory


def _session(device="cpu", *, chunk_size=1):
    model, prompt, ids, _ = _workload("qwen2_5_vl", device, 2309, 7, 1, 8)
    harness = MultimodalHarness(model, chunk_size=chunk_size)
    return harness, harness.prepare(prompt), ids


@pytest.mark.parametrize("size,capacity", [(1, None), (None, 2), (True, 1), (2, 0), (-2, 3), (3, 1.5),
                                           (2**20, 2**11)])
def test_page_options_validated_before_sampling(size, capacity):
    h, prefix, ids = _session()
    options = dict(page_size=size, max_pages=capacity)
    with pytest.raises(ValueError):
        h.fork(prefix, ids, **options)
    with pytest.raises(ValueError):
        h.generate_branches(prefix, 0, **options)


def test_capacity_failure_keeps_parent_and_releases_all_speculative_leases():
    """Fail in a later group while earlier groups still appear in the traceback."""
    h, prefix, ids = _session()
    root = h.fork(prefix, ids[:, :2], page_size=4, max_pages=2)
    before = root.page_stats
    assert before.live_pages == before.batch_pages == len(prefix.cache.kv.layers)
    assert before.reserved_bytes == 4 * root.private_kv_bytes
    assert before.copied_bytes == 0 and before.written_bytes == root.private_kv_bytes
    expected = root.materialize(h.model, 0)
    forecast = root.plan_advance([1] * 3, parents=[0, 0, 0])
    assert not forecast.fits and set(forecast.required) == {3}
    assert root.page_stats == before
    # First child extends slot 0, second forks it into slot 1. No third
    # slot exists. Keep the exception alive while immediately retrying.
    with pytest.raises(MemoryError, match="max_pages") as error:
        h.advance(root, ids[:, 2:3].expand(3, 1), parents=[0, 0, 0])
    assert error.value.__traceback__ is not None and root.page_stats == before
    retry = root.plan_advance(torch.tensor([1, 1]), parents=[0, 0])
    assert retry.fits and set(retry.required) == {2}
    children = h.advance(root, ids[:, 2:4].T, parents=[0, 0])
    assert sum(retry.required) == children.page_stats.live_pages
    assert not root.plan_advance([1]).fits
    assert children.page_stats.live_pages == 2 * before.live_pages
    assert children.page_stats.copied_bytes == root.private_kv_bytes
    assert children.page_stats.written_bytes == root.private_kv_bytes
    actual = root.materialize(h.model, 0)
    for cached, old in zip(actual.kv.layers, expected.kv.layers, strict=True):
        for name, tensor in cached.items():
            assert torch.equal(tensor, old[name])
    del children
    assert root.page_stats == before
    # Both writes to the former high-water marks must now be copy free.
    alternative = h.advance(root, ids[:, 5:7])
    assert alternative.page_stats.copied_bytes == 0
    assert alternative.page_stats.live_pages == before.live_pages
    torch.testing.assert_close(alternative.logits, h.fork(prefix, torch.cat((ids[:, :2], ids[:, 5:7]), 1)).logits)


def test_repeated_parents_share_complete_pages_and_drop_unselected_rows():
    h, prefix, ids = _session(chunk_size=4)
    with torch.inference_mode():
        root = h.fork(prefix, ids[:, :6], page_size=2, max_pages=6)
    # Alternate inference_mode and ordinary no_grad on a single arena.
    kids = h.advance(root, ids[:, 6:].T, parents=[0, 0])
    layers = len(prefix.cache.kv.layers)
    token = root.private_kv_bytes // 6
    assert kids.page_stats.copied_bytes == 0 and kids.page_stats.written_bytes == token * 2
    assert kids.page_stats.batch_pages == 5 * layers
    assert kids.page_stats.batch_bytes == token * 10
    assert kids.private_kv_bytes == token * 14
    assert kids.retained_kv_bytes == prefix.cache.kv.nbytes + token * 14
    survivor = h.advance(kids, ids[:, :1], parents=[1])
    assert survivor.page_stats.batch_pages == 4 * layers
    assert survivor.page_stats.live_pages == 5 * layers
    del kids
    assert survivor.page_stats.live_pages == 4 * layers
    assert survivor.page_stats.reserved_bytes == root.page_stats.reserved_bytes
    assert h.fork(prefix, ids).page_stats is None
    with pytest.raises(ValueError, match="storage policy"):
        h.generate_branches(root, 2, page_size=4, max_pages=5)


def test_evicted_left_fragment_is_neither_copied_nor_read():
    arena = BranchArena(8, 2)
    values = torch.arange(7, dtype=torch.float32).reshape(1, 1, 7, 1)
    with arena.update() as step:
        row, = step.append(0, dict(key=values, value=-values), (7,), None, None)
    past = [SimpleNamespace(layers=[row])] * 2
    fresh = torch.tensor([8., 9.]).reshape(2, 1, 1, 1)
    with arena.update() as step:
        rows = step.append(0, dict(key=fresh, value=-fresh), (1, 1), past, limit=3)
    assert step.copied == 2 * row.pool.token_bytes
    assert step.written == 2 * row.pool.token_bytes
    for i, child in enumerate(rows):
        assert child.start == 5 and child.length == 3
        assert child.materialize()["key"].flatten().tolist() == [5, 6, 8 + i]
    assert row.materialize()["key"].flatten().tolist() == list(range(7))


def test_expired_and_padding_slots_cannot_contaminate_tiled_attention():
    arena = BranchArena(3, 4)
    values = torch.arange(12, dtype=torch.float32).reshape(2, 1, 6, 1)
    with arena.update() as step:
        rows = step.append(0, dict(key=values, value=-values), (6, 1), None, None)
    pool = rows[0].pool
    pool.value[7:].fill_(torch.nan)
    history = PageHistory(rows[::-1])
    key, value = history.tile(history.table(), torch.arange(-6, 0), 1, 2)
    assert key.flatten().tolist() == [0.] * 5 + [6.] + list(range(6))
    assert torch.equal(value, -key)
    with pytest.raises(ValueError, match="one private"):
        history.validate(values, values, 3)
    with pytest.raises(ValueError, match="projections"):
        history.validate(values.double(), values, 2)


def test_plan_validates_inputs_and_counts_overlapping_multitoken_children():
    h, prefix, ids = _session()
    with pytest.raises(ValueError, match="paged"):
        h.fork(prefix, ids).plan_advance([1])
    root = h.fork(prefix, ids[:, :3], page_size=4, max_pages=8)
    for sizes in (None, [], [0], [True], [1.5], [2, 1], ids):
        with pytest.raises(ValueError):
            root.plan_advance(sizes)
    with pytest.raises(ValueError):
        root.plan_advance([1], parents=[-1])
    plan = root.plan_advance([4, 6], parents=[0, 0])
    assert plan.fits and set(plan.required) == {5}
    children = h.advance(root, ids.expand(2, -1), [4, 6], parents=[0, 0])
    assert sum(plan.required) == children.page_stats.live_pages


def test_arena_rejects_unsynchronized_thread_access():
    h, prefix, ids = _session()
    state = h.fork(prefix, ids, page_size=4, max_pages=3)
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="thread"):
        pool.submit(state.materialize, h.model, 0).result()
    assert state.materialize(h.model, 0).length == prefix.cache.length + 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_stream_switch_rejected_before_kv_is_reused():
    h, prefix, ids = _session("cuda")
    state = h.fork(prefix, ids, page_size=4, max_pages=3)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        h.advance(state, ids[:, :1])
    assert h.advance(state, ids[:, :1]).lengths == (9,)
