"""Independent layout and allocation regressions for multimodal KV migration.

https://docs.pytorch.org/docs/2.8/generated/torch.gather.html
"""

from itertools import product

import pytest
import torch

from coai.cache_utils import DecoderCache
from coai.generation.multimodal import MultimodalCache
from coai.inference.ragged_copy import copy_rectangles, source_rows, visible_lengths
from coai.inference.ragged_plan import plan_ragged


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _layout(lengths, size, policy="bucket"):
    return plan_ragged(lengths, bytes_per_token=32, max_batch_size=size,
                       max_kv_bytes=2**32, policy=policy)


def _parents(plan, side, suffix, device, *, heads=3, dim=5, layers=2):
    """Noncontiguous source strides and cursors unrelated to physical widths."""
    owner = object()
    caches = []
    for g in plan.groups:
        width = g.width + suffix.size(1)
        mask = torch.zeros(len(g.rows), width, device=device, dtype=torch.bool)
        for lane, row in enumerate(g.rows):
            start = g.width - plan.lengths[row] if side == "left" else 0
            mask[lane, start:start + plan.lengths[row]] = True
            mask[lane, g.width:] = suffix[row]
        planes = []
        for depth in range(layers):
            values = torch.arange(len(g.rows) * width * heads * dim, device=device, dtype=torch.float32)
            block = values.reshape(len(g.rows), width, heads, dim).transpose(1, 2)
            planes.append(dict(key=block + depth, value=-block - depth - 1))
        cache = DecoderCache(owner, width, len(g.rows), tuple(planes))
        positions = torch.tensor([4 + 17 * row for row in g.rows], device=device)
        caches.append(MultimodalCache(cache, mask, positions))
    return tuple(caches)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("before,after", tuple(product(("left", "right"), repeat=2)))
@pytest.mark.parametrize("steps", (0, 1, 6))
def test_visible_planes_and_copy_isolation(device, before, after, steps):
    lengths = (15, 6, 13, 3, 22)
    source_plan = _layout(lengths, 3)
    suffix = torch.tensor([[1, 0, 1, 1, 0, 1], [1]*6, [0]*6, [0, 1, 1, 0, 0, 0], [1]*6],
                          dtype=torch.bool, device=device)[:, :steps]
    old = _parents(source_plan, before, suffix, device)
    selected = (2, 0, 3, 1, 4, 0)
    rows = source_rows(source_plan, old, before, selected)
    assert rows[1] is rows[-1]
    expected_lengths = tuple(lengths[i] + int(suffix[i].sum()) for i in selected)
    assert visible_lengths(rows) == expected_lengths
    plan = _layout(expected_lengths, 2)
    new = copy_rectangles(rows, plan, after)
    prior = {r: (c, lane) for g, c in zip(source_plan.groups, old) for lane, r in enumerate(g.rows)}
    for g, result in zip(plan.groups, new, strict=True):
        for lane, dest in enumerate(g.rows):
            cache, src = prior[selected[dest]]
            assert result.kv.owner is cache.kv.owner
            size = expected_lengths[dest]
            active = torch.arange(g.width, device=device)
            active = active < size if after == "right" else active >= g.width - size
            assert torch.equal(result.key_mask[lane], active)
            assert result.next_position[lane] == cache.next_position[src]
            for p, q in zip(cache.kv.layers, result.kv.layers, strict=True):
                for name in p:
                    assert torch.equal(p[name][src, :, cache.key_mask[src]], q[name][lane, :, active])
                    assert torch.count_nonzero(q[name][lane, :, ~active]) == 0
                    assert q[name].data_ptr() != p[name].data_ptr()
    # Mutating a child in this test must leave both its sibling and the parent intact.
    by_row = {r: (c, lane) for g, c in zip(plan.groups, new) for lane, r in enumerate(g.rows)}
    one, i = by_row[1]
    two, j = by_row[len(selected) - 1]
    sibling = two.kv.layers[0]["value"][j].clone()
    one.kv.layers[0]["value"][i].fill_(123)
    assert torch.equal(sibling, two.kv.layers[0]["value"][j])
    assert all(torch.all(c.kv.layers[0]["value"] < 0) for c in old)


def test_interleaved_suffix_indices_reused_across_layers_and_duplicated_rows(monkeypatch):
    from coai.inference import ragged_copy

    plan = _layout([10, 5], 2)
    suffix = torch.tensor([[True, False, True], [True, True, True]])
    before = _parents(plan, "right", suffix, "cpu", layers=4)
    repeated = source_rows(plan, before, "right", (0, 0, 1, 0))
    calls = []
    original = ragged_copy._indices

    def observe(mask, count):
        calls.append((mask.numel(), count))
        return original(mask, count)

    monkeypatch.setattr(ragged_copy, "_indices", observe)
    copy_rectangles(repeated, _layout(visible_lengths(repeated), 1), "left")
    assert calls == [(3, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator regression")
def test_compaction_never_materializes_a_second_long_prompt_plane():
    plan = _layout([32768], 1)
    suffix = torch.tensor([[True, False, True]], device="cuda")
    before = _parents(plan, "right", suffix, "cuda", heads=8, dim=32, layers=1)
    rows = source_rows(plan, before, "right", (0,))
    dest = _layout(visible_lengths(rows), 1)
    copy_rectangles(rows, dest, "left")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    after, = copy_rectangles(rows, dest, "left")
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # The old per-layer index_select path needed a 32 MiB scratch plane.
    # Allow allocator rounding, metadata and suffix rank indices.
    assert after.kv.nbytes <= peak < after.kv.nbytes + (8 << 20)
