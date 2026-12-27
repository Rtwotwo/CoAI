"""CPU-only checks for copying live KV under two independent byte limits."""

from dataclasses import FrozenInstanceError
from itertools import combinations, product

import pytest

from coai.inference.ragged_plan import RaggedGroup, RaggedPlan, RepackPlan, plan_repack


def _partition_costs(lengths, limit):
    """Try every subset that can share the first row, then partition the rest."""
    if not lengths:
        yield 0, 0
        return
    for size in range(1, min(limit, len(lengths)) + 1):
        for peers in combinations(range(1, len(lengths)), size - 1):
            width = max(lengths[i] for i in (0, *peers))
            rest = tuple(lengths[i] for i in range(1, len(lengths)) if i not in peers)
            for count, slots in _partition_costs(rest, limit):
                yield count + 1, slots + size * width


@pytest.mark.parametrize("n", range(1, 5))
def test_bucket_matches_every_partition_at_crossed_byte_boundaries(n):
    unit, resident, reserve = 5, 3, 2
    for lengths in product((1, 3, 7), repeat=n):
        parent = (sum(lengths) + 1) * unit
        for limit in range(1, n + 1):
            costs = set(_partition_costs(lengths, limit))
            # Cross every possible copy and continuation threshold, including
            # the last byte before each threshold and copies without a cap.
            final = {resident + (slots + n * reserve) * unit - delta
                     for _, slots in costs for delta in (0, 1)}
            overlap = {resident + parent + slots * unit - delta
                       for _, slots in costs for delta in (0, 1)}
            for budget, cap in product(final, overlap | {None}):
                args = dict(parent_kv_bytes=parent, resident_bytes=resident, bytes_per_token=unit,
                            max_kv_bytes=budget, max_overlap_kv_bytes=cap, reserve_tokens=reserve,
                            max_batch_size=limit)
                affordable = [(k, s) for k, s in costs
                              if resident + (s + n * reserve) * unit <= budget]
                feasible = [(k, s) for k, s in affordable
                            if cap is None or resident + parent + s * unit <= cap]
                if not feasible:
                    error = "overlap" if affordable else "max_kv_bytes"
                    with pytest.raises(ValueError, match=error):
                        plan_repack(lengths, **args)
                    continue

                plan = plan_repack(lengths, **args)
                dest = plan.destination
                rows = [i for group in dest.groups for i in group.rows]
                assert rows == sorted(range(n), key=lengths.__getitem__)
                for group in dest.groups:
                    assert 1 <= len(group.rows) <= limit
                    assert group.width == max(lengths[i] for i in group.rows)
                slots = sum(len(g.rows) * g.width for g in dest.groups)
                assert (len(dest.groups), slots) == min(feasible)
                assert dest.lengths == lengths
                assert dest.policy == "bucket"
                assert dest.max_kv_bytes == budget - resident
                assert dest.reserve_tokens == reserve
                assert dest.valid_tokens == sum(lengths)
                assert dest.padded_tokens == slots
                assert dest.kv_bytes == slots * unit
                assert dest.reserved_kv_bytes == (slots + n * reserve) * unit
                assert plan.reserved_kv_bytes == resident + dest.reserved_kv_bytes <= budget
                assert plan.overlap_kv_bytes == resident + parent + slots * unit
                assert plan.minimum_overlap_kv_bytes == resident + parent + sum(lengths) * unit
                assert plan.max_overlap_kv_bytes == cap
                assert cap is None or plan.overlap_kv_bytes <= cap


def test_forked_destination_is_immutable_and_reserves_only_after_copy():
    lengths = [7, 2, 7, 3]
    args = dict(parent_kv_bytes=60, bytes_per_token=5, max_kv_bytes=227,
                resident_bytes=3, reserve_tokens=4)
    assert len(plan_repack(lengths, **args).destination.groups) == 1
    plan = plan_repack(lengths, max_overlap_kv_bytes=163, **args)
    assert isinstance(plan, RepackPlan)
    assert isinstance(plan.destination, RaggedPlan)
    assert (plan.parent_kv_bytes, plan.resident_bytes) == (60, 3)
    assert plan.destination.groups == (RaggedGroup((1, 3), 3), RaggedGroup((0, 2), 7))
    assert plan.destination.max_kv_bytes == 224
    assert plan.minimum_overlap_kv_bytes == 158
    assert plan.overlap_kv_bytes == 163
    assert plan.reserved_kv_bytes == 183
    lengths.clear()
    assert plan.destination.lengths == (7, 2, 7, 3)
    assert plan == plan_repack(plan.destination.lengths, max_overlap_kv_bytes=163, **args)
    with pytest.raises(FrozenInstanceError):
        plan.resident_bytes = 0
    with pytest.raises(FrozenInstanceError):
        plan.destination.max_kv_bytes = 0


def test_dropped_rows_still_count_towards_parent_and_overlap():
    args = dict(parent_kv_bytes=128, resident_bytes=3, bytes_per_token=4)
    plan = plan_repack([1], max_kv_bytes=131, **args)
    assert plan.max_overlap_kv_bytes is None
    assert plan.overlap_kv_bytes == plan.minimum_overlap_kv_bytes == 135
    assert plan.reserved_kv_bytes == 7
    with pytest.raises(ValueError, match="parent.*max_kv_bytes"):
        plan_repack([1], max_kv_bytes=130, **args)
    with pytest.raises(ValueError, match="overlap"):
        plan_repack([1], max_kv_bytes=131, max_overlap_kv_bytes=134, **args)


def test_overlap_can_allow_only_some_equally_costly_merges():
    # Each pair can merge for three padding slots. Crossing between pairs
    # costs more, so every affordable merge should use exactly three slots.
    lengths = tuple(x for start in range(1, 100, 10) for x in (start, start + 3))
    parent = sum(lengths) * 7
    args = dict(parent_kv_bytes=parent, bytes_per_token=7, max_kv_bytes=parent + 210,
                max_batch_size=2)
    for merges in range(11):
        cap = 2 * parent + merges * 3 * 7
        plan = plan_repack(lengths, max_overlap_kv_bytes=cap, **args)
        assert len(plan.destination.groups) == len(lengths) - merges
        assert plan.overlap_kv_bytes == cap
        assert plan.reserved_kv_bytes == cap - parent
        if merges:
            short = plan_repack(lengths, max_overlap_kv_bytes=cap - 1, **args)
            assert len(short.destination.groups) == len(plan.destination.groups) + 1
        else:
            with pytest.raises(ValueError, match="overlap"):
                plan_repack(lengths, max_overlap_kv_bytes=cap - 1, **args)


@pytest.mark.parametrize("policy, physical", [("individual", 50), ("padded", 90)])
def test_fixed_policies_preserve_order_and_require_both_budgets(policy, physical):
    lengths = (6, 1, 3)
    args = dict(parent_kv_bytes=65, resident_bytes=3, bytes_per_token=5,
                policy=policy, reserve_tokens=2)
    budget = 3 + physical + 30
    cap = 3 + 65 + physical
    plan = plan_repack(lengths, max_kv_bytes=budget, max_overlap_kv_bytes=cap, **args)
    assert plan.destination.policy == policy
    if policy == "individual":
        assert plan.destination.groups == tuple(RaggedGroup((i,), w) for i, w in enumerate(lengths))
    else:
        assert plan.destination.groups == (RaggedGroup((0, 1, 2), 6),)
        with pytest.raises(ValueError, match="max_batch_size"):
            plan_repack(lengths, max_kv_bytes=budget, max_batch_size=2, **args)
    assert plan.minimum_overlap_kv_bytes == 118
    assert plan.overlap_kv_bytes == cap
    assert plan.reserved_kv_bytes == budget
    with pytest.raises(ValueError, match="overlap"):
        plan_repack(lengths, max_kv_bytes=budget, max_overlap_kv_bytes=cap - 1, **args)
    with pytest.raises(ValueError, match="max_kv_bytes"):
        plan_repack(lengths, max_kv_bytes=budget - 1, max_overlap_kv_bytes=cap, **args)


def test_large_integers_preserve_a_single_byte_difference():
    width = 2**100 + 1
    lengths = (width, width - 1)
    parent = 2 * width * 7
    cap = 2 * parent + 1
    args = dict(parent_kv_bytes=parent, resident_bytes=1, bytes_per_token=7,
                max_kv_bytes=cap, reserve_tokens=width)
    full = plan_repack(lengths, max_overlap_kv_bytes=cap, **args)
    split = plan_repack(lengths, max_overlap_kv_bytes=cap - 1, **args)
    assert len(full.destination.groups) == 1
    assert full.overlap_kv_bytes == full.reserved_kv_bytes == cap
    assert len(split.destination.groups) == 2
    assert split.overlap_kv_bytes == split.reserved_kv_bytes == cap - 7


@pytest.mark.parametrize("name", [
    "parent_kv_bytes", "bytes_per_token", "max_kv_bytes", "max_overlap_kv_bytes",
    "resident_bytes", "reserve_tokens", "max_batch_size",
])
def test_reject_invalid_integers(name):
    invalid = [True, False, -1, 1.0, "1"]
    if name != "max_overlap_kv_bytes":
        invalid.append(None)
    if name not in ("resident_bytes", "reserve_tokens"):
        invalid.append(0)
    for value in invalid:
        args = dict(parent_kv_bytes=8, bytes_per_token=2, max_kv_bytes=64)
        args[name] = value
        with pytest.raises(ValueError, match=name):
            plan_repack([1], **args)


def test_reject_misaligned_parent_invalid_lengths_and_unknown_policy():
    args = dict(parent_kv_bytes=8, bytes_per_token=2, max_kv_bytes=64)
    with pytest.raises(ValueError, match="parent_kv_bytes.*bytes_per_token"):
        plan_repack([1], parent_kv_bytes=7, bytes_per_token=2, max_kv_bytes=64)
    for lengths in (None, "12", b"12", bytearray(b"12"), {1, 2}, iter([1])):
        with pytest.raises(TypeError, match="lengths"):
            plan_repack(lengths, **args)
    for lengths in ([], [1, 0], [-1], [True], [1.0], ["1"], [None]):
        with pytest.raises(ValueError, match="lengths"):
            plan_repack(lengths, **args)
    for policy in ("", "Bucket", "greedy", True, None, []):
        with pytest.raises(ValueError, match="policy"):
            plan_repack([1], policy=policy, **args)
