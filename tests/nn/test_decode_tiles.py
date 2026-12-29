"""Exhaustive and randomized oracles for visual continuation layouts."""

from itertools import product

import pytest
import torch

from coai.nn.attn.cross import TileIndex, plan_decode_tiles


def _compare(route, bank, *, index=None, broadcast=False):
    """Compare each retained occurrence with independent dense indexing."""
    plan = plan_decode_tiles(route, index=index, broadcast=broadcast)
    if not route.any():
        assert plan is None
        return
    patches = 3
    slots = torch.arange(route.numel()).view_as(route)
    expected = bank if index is None else index.materialize(bank, patches)
    packed = plan.gather(bank, patches)
    assert packed.untyped_storage().data_ptr() != bank.untyped_storage().data_ptr()
    assert packed.untyped_storage().nbytes() <= bank.untyped_storage().nbytes()
    expected_width = route.any(0).sum() if broadcast else route.sum(1).max()
    assert plan.columns.size(1) == expected_width
    assert torch.equal(plan.visible.sum(1), route.sum(1))
    if plan.index is not None:
        packed = plan.index.materialize(packed, patches)
    new_slots = plan.remap_slots(slots)
    for row, mask in enumerate(route):
        keep = plan.visible[row]
        assert new_slots[row, keep].tolist() == slots[row, mask].tolist()
        assert (new_slots[row, ~keep] == -1).all()
        wanted = expected[row, :, mask.repeat_interleave(patches)]
        actual = packed[row, :, keep.repeat_interleave(patches)]
        torch.testing.assert_close(actual, wanted, atol=0, rtol=0)
        if not plan.broadcast:
            assert not packed[row, :, (~keep).repeat_interleave(patches)].any()


@pytest.mark.parametrize("layout", ["private", "broadcast", "indexed"])
def test_every_two_row_mask(layout):
    bank = torch.randn(2 if layout == "private" else 1, 2, 9, 3).transpose(1, 3)
    index = None
    if layout == "broadcast":
        bank = bank.expand(2, -1, -1, -1)
    elif layout == "indexed":
        index = TileIndex([[2, 0, 2], [0, 1, 2]], tiles=3, block_size=2, device="cpu")
    for flags in product([False, True], repeat=6):
        _compare(torch.tensor(flags).view(2, 3), bank, index=index, broadcast=layout == "broadcast")


def test_random_address_orders_holes_and_padding():
    generator = torch.Generator().manual_seed(390)
    for _ in range(35):
        bank = torch.randn(1, 2, 15, 4, generator=generator)
        ids = torch.randint(-1, 5, (5, 7), generator=generator)
        index = TileIndex(ids.tolist(), tiles=5, block_size=2, device="cpu")
        mask = (torch.rand((5, 7), generator=generator) > 0.4) & (ids >= 0)
        _compare(mask, bank, index=index)


def test_broadcast_alignment_has_holes_and_preserves_order():
    index = TileIndex([[2, 1, 0], [1, 0, -1], [2, 0, -1]], tiles=3, block_size=1, device="cpu")
    plan = plan_decode_tiles(index.ids >= 0, index=index)
    assert plan.broadcast
    assert plan.sources.tolist() == [2, 1, 0]
    assert plan.columns.tolist() == [[0, 1, 2], [-1, 0, 1], [0, -1, 1]]


def test_incompatible_row_orders_and_duplicate_columns_keep_indirection():
    index = TileIndex([[2, 0], [0, 2], [0, 0]], tiles=3, block_size=1, device="cpu")
    plan = plan_decode_tiles(index.ids >= 0, index=index)
    assert not plan.broadcast
    assert plan.sources.tolist() == [2, 0]
    assert plan.index.ids.tolist() == [[0, 1], [1, 0], [1, 1]]
    assert plan.index.block_size == 1


def test_disjoint_broadcast_routes_keep_one_source_per_surviving_tile():
    route = torch.tensor([[False, True, False], [False, False, True]])
    plan = plan_decode_tiles(route, broadcast=True)
    assert plan.index is None and plan.broadcast
    assert plan.sources.tolist() == [1, 2]
    assert plan.columns.tolist() == [[1, -1], [-1, 2]]


def test_invalid_routes_fail_before_reading_any_operand():
    index = TileIndex([[0, -1]], tiles=1, block_size=1, device="cpu")
    route = torch.ones((1, 2), dtype=torch.bool)
    for invalid in (route.float(), route[:, :0], route[None]):
        with pytest.raises(ValueError):
            plan_decode_tiles(invalid)
    with pytest.raises(ValueError, match="missing"):
        plan_decode_tiles(route, index=index)
    with pytest.raises(ValueError, match="Address"):
        plan_decode_tiles(route[:, :1], index=index)
    with pytest.raises(ValueError, match="either"):
        plan_decode_tiles(route, index=index, broadcast=True)
    plan = plan_decode_tiles(route)
    with pytest.raises(ValueError, match="geometry"):
        plan.gather(torch.randn(1, 3, 3, 2), 3)
    with pytest.raises(ValueError, match="Private"):
        plan.gather(torch.randn(2, 3, 6, 2), 3)
    with pytest.raises(ValueError, match="slot"):
        plan.remap_slots(torch.zeros_like(route))
    with pytest.raises(ValueError, match="single physical"):
        plan_decode_tiles(route.expand(2, -1), broadcast=True).gather(torch.randn(2, 1, 6, 2), 3)
