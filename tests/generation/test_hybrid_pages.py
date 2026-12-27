"""Exact page reuse, variant lookup, lifetime and reservation accounting."""

from types import SimpleNamespace

import pytest
import torch

from coai.generation.prefix.hybrid_pages import HybridPagePool, restore_page_layers
from coai.generation.prefix.plan import PrefixBlock


def history(keys, value=None):
    key = keys.reshape(1, 1, 6, 2)
    return SimpleNamespace(length=6, layers=(
        {"memory": torch.zeros(1, 2), "conv": torch.ones(1, 2)},
        {"key": key, "value": key + 1 if value is None else value.reshape_as(key)},
        {"key": -key, "value": key + 2},
    ))


def edge(pool, kv, identities=b"abc", namespace="n", parent=None):
    blocks = tuple(PrefixBlock(2 * i, bytes([c])) for i, c in enumerate(identities, 1))
    pending = pool.prepare(namespace, parent, blocks, kv)
    pages = pool.allocate(pending, kv, None)
    pool.commit(pending, pages)
    return SimpleNamespace(pages=pages, layers=(kv.layers[0], {}, {}), stop=6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_exact_bytes_across_all_planes_and_multiple_variants(dtype):
    pool = HybridPagePool()
    data = torch.arange(12, dtype=dtype)
    value = data.clone()
    value[4] = float("nan")
    base = edge(pool, history(data, value))
    changed = value.clone()
    changed[0] = -0.
    other = edge(pool, history(data, changed))
    assert base.pages[0] is not other.pages[0]
    assert base.pages[1:] == other.pages[1:]
    assert edge(pool, history(data, changed)).pages == other.pages
    assert edge(pool, history(data, value)).pages == base.pages
    third = history(data, value)
    third.layers[-1]["value"][0, 0, -1, -1] += 1
    tail = edge(pool, third)
    assert tail.pages[:2] == base.pages[:2]
    assert tail.pages[2] is not base.pages[2]
    result = restore_page_layers([base])
    assert not result[1]["value"][0, 0, 0, 0].signbit()
    assert torch.isnan(result[1]["value"][0, 0, 2, 0])
    assert pool.mismatched > 0


def test_page_identity_includes_ancestors_and_namespace_even_for_equal_values():
    pool = HybridPagePool()
    kv = history(torch.arange(12.))
    base = edge(pool, kv)
    fork = edge(pool, kv, b"axc")
    private = edge(pool, kv, namespace="other")
    assert set(base.pages).intersection(fork.pages) == {base.pages[0]}
    assert not set(base.pages).intersection(private.pages)
    page_bytes = 2 * 2 * 4 * 4
    assert pool.audit([base, fork, private]) == (8 * page_bytes, page_bytes, 8, 9)
    assert pool.release(base.pages) == page_bytes
    assert pool.audit([fork, private]) == (6 * page_bytes, 0, 6, 6)
    assert pool.release(fork.pages) == pool.release(private.pages) == 0
    assert pool.audit([]) == (0, 0, 0, 0)
    with pytest.raises(RuntimeError, match="unowned"):
        pool.release(private.pages)


def test_page_keys_are_independent_of_the_physical_edge_layout():
    pool = HybridPagePool()
    kv = history(torch.arange(12.))
    original = edge(pool, kv)
    # A later promotion saves two blocks, followed by a one-block edge.
    head = SimpleNamespace(pages=original.pages[:2], stop=4)
    pending = pool.prepare("n", head, (PrefixBlock(6, b"c"),), kv)
    assert pending.credit == original.pages[-1].size
    assert pool.allocate(pending, kv, None) == original.pages[-1:]


def test_source_eviction_during_reservation_withdraws_the_old_byte_credit():
    pool = HybridPagePool()
    data = torch.arange(12.)
    kv = history(data)
    original = edge(pool, kv)
    request = (PrefixBlock(2, b"a"), PrefixBlock(6, b"d"))
    pending = pool.prepare("n", None, request, kv)
    assert pending.credit == original.pages[0].size
    assert pool.release(original.pages, pending) == 0
    assert pending.credit == 0 and pool.audit([]) == (0, 0, 0, 0)
    pages = pool.allocate(pending, kv, None)
    assert not pool._variants
    pool.commit(pending, pages)
    assert pages[0] is original.pages[0] and pages[0].references == 1
    data.zero_()
    assert pages[0].columns[0].sum() == 6
    assert sum(page.size for page in pages) == pool.audit([SimpleNamespace(pages=pages)])[0]


def test_abandoned_reservations_and_private_reads_never_change_ownership():
    pool = HybridPagePool()
    kv = history(torch.arange(12.))
    node = edge(pool, kv)
    expected = pool.audit([node])
    pending = pool.prepare("n", None, (PrefixBlock(2, b"a"), PrefixBlock(6, b"z")), kv)
    pool.allocate(pending, kv, None)
    assert pool.audit([node]) == expected
    layers = restore_page_layers([node])
    for layer in layers:
        for t in layer.values():
            t.zero_()
    torch.testing.assert_close(restore_page_layers([node]), kv.layers, rtol=0., atol=0.)
    for p in node.pages:
        assert all(t.untyped_storage().nbytes() == t.nbytes for t in p.columns)
