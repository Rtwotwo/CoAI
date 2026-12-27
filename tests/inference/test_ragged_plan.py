"""CPU-only checks for offline grouping under one cumulative KV allowance."""

from dataclasses import FrozenInstanceError
from itertools import product

import pytest

from coai.inference.ragged_plan import RaggedGroup, RaggedPlan, plan_ragged


def _partition_costs(lengths, limit):
    """Enumerate all set partitions, without sorting or assuming contiguous groups."""
    groups = []
    best = {}

    def assign(row):
        if row == len(lengths):
            slots = sum(len(g) * max(lengths[i] for i in g) for g in groups)
            count = len(groups)
            best[count] = min(slots, best.get(count, slots))
            return
        # A row can join any earlier group, including across intervening
        # assignments, or start the next group in order of first appearance.
        for group in groups:
            if len(group) < limit:
                group.append(row)
                assign(row + 1)
                group.pop()
        groups.append([row])
        assign(row + 1)
        groups.pop()

    assign(0)
    return best


@pytest.mark.parametrize("n", range(1, 6))
def test_bucket_matches_all_partitions_at_every_cost_boundary(n):
    for lengths in product((1, 3, 7), repeat=n):
        for limit in range(1, n + 1):
            costs = _partition_costs(lengths, limit)
            for slots in set(costs.values()):
                for shortfall in (0, 1):
                    budget = (slots + 2 * n) * 5 - shortfall
                    feasible = [(k, v) for k, v in costs.items() if (v + 2 * n) * 5 <= budget]
                    if not feasible:
                        with pytest.raises(ValueError, match="max_kv_bytes"):
                            plan_ragged(lengths, bytes_per_token=5, max_kv_bytes=budget,
                                        reserve_tokens=2, max_batch_size=limit)
                        continue
                    plan = plan_ragged(lengths, bytes_per_token=5, max_kv_bytes=budget,
                                       reserve_tokens=2, max_batch_size=limit)
                    rows = [i for group in plan.groups for i in group.rows]
                    assert rows == sorted(range(n), key=lengths.__getitem__)
                    for group in plan.groups:
                        assert 1 <= len(group.rows) <= limit
                        assert group.width == max(lengths[i] for i in group.rows)
                    physical = sum(len(g.rows) * g.width for g in plan.groups)
                    assert (len(plan.groups), physical) == min(feasible)
                    assert plan.padded_tokens == physical
                    assert plan.kv_bytes == physical * 5
                    assert plan.reserved_kv_bytes == (physical + 2 * n) * 5 <= budget


def test_stable_original_indices_and_immutable_accounting():
    lengths = [9, 2, 2, 10, 8, 2, 3]
    args = dict(bytes_per_token=6, max_kv_bytes=1000, reserve_tokens=2, max_batch_size=4)
    plan = plan_ragged(lengths, **args)
    assert isinstance(plan, RaggedPlan)
    assert plan.policy == "bucket"
    assert plan.groups == (RaggedGroup((1, 2, 5, 6), 3), RaggedGroup((4, 0, 3), 10))
    assert plan.lengths == tuple(lengths)
    assert (plan.bytes_per_token, plan.max_kv_bytes, plan.reserve_tokens) == (6, 1000, 2)
    assert (plan.valid_tokens, plan.padded_tokens) == (36, 42)
    assert (plan.kv_bytes, plan.reserved_kv_bytes) == (252, 336)
    lengths[0] = 99
    assert plan.lengths[0] == 9
    assert plan_ragged(plan.lengths, **args) == plan
    with pytest.raises(FrozenInstanceError):
        plan.groups[0].width = 10
    with pytest.raises(FrozenInstanceError):
        plan.reserve_tokens = 0


def test_individual_and_padded_preserve_order_and_charge_reserve_per_row():
    lengths = (6, 1, 3)
    individual = plan_ragged(lengths, policy="individual", max_batch_size=1,
                             bytes_per_token=7, reserve_tokens=2, max_kv_bytes=112)
    assert individual.policy == "individual"
    assert individual.groups == tuple(RaggedGroup((i,), w) for i, w in enumerate(lengths))
    assert individual.valid_tokens == individual.padded_tokens == 10
    assert (individual.kv_bytes, individual.reserved_kv_bytes) == (70, 112)

    args = dict(policy="padded", bytes_per_token=7, reserve_tokens=2)
    padded = plan_ragged(lengths, max_kv_bytes=168, max_batch_size=3, **args)
    assert padded.policy == "padded"
    assert padded.groups == (RaggedGroup((0, 1, 2), 6),)
    assert (padded.valid_tokens, padded.padded_tokens) == (10, 18)
    assert (padded.kv_bytes, padded.reserved_kv_bytes) == (126, 168)
    with pytest.raises(ValueError, match="max_kv_bytes"):
        plan_ragged(lengths, max_kv_bytes=167, **args)
    with pytest.raises(ValueError, match="max_batch_size"):
        plan_ragged(lengths, max_kv_bytes=168, max_batch_size=2, **args)


@pytest.mark.parametrize("policy", ["individual", "bucket", "padded"])
def test_one_byte_short_of_all_live_rows_is_infeasible(policy):
    with pytest.raises(ValueError, match="max_kv_bytes"):
        plan_ragged([7] * 3, bytes_per_token=5, reserve_tokens=2,
                    max_kv_bytes=3 * 9 * 5 - 1, policy=policy)


def test_budget_can_afford_only_some_equally_costly_merges():
    # Each of ten pairs needs three padding slots. All ten group-count
    # changes tie at one penalty, including counts inside the jump.
    lengths = tuple(x for base in range(1, 100, 10) for x in (base, base + 3))
    for merges in range(11):
        slots = sum(lengths) + 3 * merges
        args = dict(bytes_per_token=11, max_kv_bytes=(slots + 3) * 11 - 1, max_batch_size=2)
        plan = plan_ragged(lengths, **args)
        assert (len(plan.groups), plan.padded_tokens) == (20 - merges, slots)
        assert plan == plan_ragged(lengths, **args)


def test_integer_precision_and_single_byte_threshold():
    width = 2**100 + 1
    args = dict(bytes_per_token=7, reserve_tokens=width, max_batch_size=width)
    lengths = (width, width - 1)
    budget = 4 * width * 7
    full = plan_ragged(lengths, max_kv_bytes=budget, **args)
    assert full.groups == (RaggedGroup((1, 0), width),)
    assert full.reserved_kv_bytes == budget
    split = plan_ragged(lengths, max_kv_bytes=budget - 1, **args)
    assert split.groups == (RaggedGroup((1,), width - 1), RaggedGroup((0,), width))
    assert split.reserved_kv_bytes == budget - 7


@pytest.mark.parametrize("size", [8, 4, 1])
def test_large_loose_intermediate_and_minimum_capacities(size):
    # On consecutive lengths, a group of s rows costs s*(s-1)/2 padding.
    # Equal sizes uniquely minimize this sum for a fixed divisible count.
    n = 8192
    lengths = range(n, 0, -1)
    slots = sum(lengths) + n * (size - 1) // 2
    if size == 8:
        plan = plan_ragged(lengths, bytes_per_token=1, max_kv_bytes=n * n)
    else:
        plan = plan_ragged(lengths, bytes_per_token=1, max_kv_bytes=slots, max_batch_size=n)
    assert len(plan.groups) == n // size
    assert all(len(g.rows) == size for g in plan.groups)
    assert plan.kv_bytes == plan.reserved_kv_bytes == plan.padded_tokens == slots


@pytest.mark.parametrize("lengths", [None, 1, "12", b"12", bytearray(b"12"), {1, 2}, iter([1])])
def test_reject_invalid_containers(lengths):
    with pytest.raises(TypeError, match="lengths"):
        plan_ragged(lengths, bytes_per_token=1, max_kv_bytes=32)


def test_reject_empty_and_invalid_lengths():
    for lengths in ([], [0], [1, -1], [1, True], [False], [1.0], ["1"], [None]):
        with pytest.raises(ValueError, match="lengths"):
            plan_ragged(lengths, bytes_per_token=1, max_kv_bytes=32)


@pytest.mark.parametrize("name", [
    "bytes_per_token", "max_kv_bytes", "reserve_tokens", "max_batch_size",
])
def test_reject_invalid_limits_even_for_individual(name):
    invalid = [True, False, -1, 1.0, "1", None]
    if name != "reserve_tokens":
        invalid.append(0)
    for value in invalid:
        kwargs = dict(bytes_per_token=1, max_kv_bytes=32)
        kwargs[name] = value
        with pytest.raises(ValueError, match=name):
            plan_ragged([1], policy="individual", **kwargs)


@pytest.mark.parametrize("policy", ["", "Bucket", "greedy", None, True, []])
def test_reject_invalid_policy(policy):
    with pytest.raises(ValueError, match="policy"):
        plan_ragged([1], policy=policy, bytes_per_token=1, max_kv_bytes=32)
