"""CPU-only checks for prefill packing, accounting and bounded overtaking."""

from dataclasses import FrozenInstanceError, replace
from random import Random
from unittest.mock import patch

import pytest

from coai.harness.kv.prefill_plan import PrefillGroup, PrefillLimits, plan_prefill


def test_rectangular_costs_and_immutable_results():
    lengths = [5, 11, 6, 5]
    limits = PrefillLimits(108)
    assert limits == PrefillLimits(108, 8, None, 16, 2)
    groups = plan_prefill(lengths, bytes_per_token=6, limits=limits)
    assert groups == (
        PrefillGroup((0, 2, 3), 6, 16, 18, 108, (0, 0, 0)),
        PrefillGroup((1,), 11, 11, 11, 66, (2,)),
    )
    assert lengths == [5, 11, 6, 5]
    assert plan_prefill(tuple(lengths), bytes_per_token=6, limits=limits) == groups
    assert plan_prefill([], bytes_per_token=6, limits=limits) == ()
    with pytest.raises(FrozenInstanceError):
        limits.max_batch_size = 1
    with pytest.raises(FrozenInstanceError):
        groups[0].width = 1


def test_mixed_requests_save_padding_at_the_same_batch_count():
    lengths = [4, 64] * 4
    limits = PrefillLimits(256, max_batch_size=2, lookahead=4)
    packed = plan_prefill(lengths, bytes_per_token=2, limits=limits)
    fifo = plan_prefill(lengths, bytes_per_token=2, limits=replace(limits, max_bypass=0))
    assert [g.rows for g in packed] == [(0, 2), (1, 3), (4, 6), (5, 7)]
    assert [g.rows for g in fifo] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert all(g.bypasses == (0, 0) for g in fifo)
    assert sum(g.padded_tokens for g in packed) == sum(lengths)
    assert sum(g.kv_bytes for g in packed) < sum(g.kv_bytes for g in fifo)


def test_padding_cost_accounts_for_all_rows_and_breaks_ties_by_age():
    # After picking the exact match, growing both rows costs two tokens.
    # Adding the shorter row costs only one.
    limits = PrefillLimits(100, max_batch_size=3)
    groups = plan_prefill([6, 7, 6, 5], bytes_per_token=1, limits=limits)
    assert groups[0].rows == (0, 2, 3)
    pair = replace(limits, max_batch_size=2)
    assert plan_prefill([6, 7, 5], bytes_per_token=1, limits=pair)[0].rows == (0, 1)


def test_large_size_gap_can_split_a_group_even_with_spare_capacity():
    groups = plan_prefill([1, 512] * 3, bytes_per_token=1, limits=PrefillLimits(4096))
    assert [g.rows for g in groups] == [(0, 2, 4), (1, 3, 5)]
    assert groups[1].bypasses == (2, 1, 0)


@pytest.mark.parametrize("lookahead, expected", [
    (1, [(0,), (1,), (2,), (3,), (4,)]),
    (2, [(0,), (1,), (2, 3), (4,)]),
    (3, [(0, 2), (1,), (3, 4)]),
])
def test_lookahead_includes_anchor_and_refills_only_between_groups(lookahead, expected):
    limits = PrefillLimits(32, lookahead=lookahead)
    groups = plan_prefill([8, 32, 8, 8, 8], bytes_per_token=1, limits=limits)
    assert [g.rows for g in groups] == expected


def test_each_later_arrival_consumes_one_bypass_even_in_the_same_dispatch():
    limits = PrefillLimits(100, max_bypass=2)
    groups = plan_prefill([5, 100, 5, 5, 5, 5], bytes_per_token=1, limits=limits)
    assert [g.rows for g in groups] == [(0, 2, 3), (1,), (4, 5)]
    assert groups[1].bypasses == (2,)


def test_protected_non_anchor_blocks_a_second_round_of_overtaking():
    lengths = [8, 9, 100, 8, 9]
    limits = PrefillLimits(100, max_batch_size=2, max_bypass=1)
    # Row 2 cannot fit beside row 1. Row 4 fits exactly but cannot cross 2.
    strict = plan_prefill(lengths, bytes_per_token=1, limits=limits)
    assert [g.rows for g in strict] == [(0, 3), (1,), (2,), (4,)]
    assert [g.bypasses for g in strict] == [(0, 0), (1,), (1,), (0,)]
    relaxed = plan_prefill(lengths, bytes_per_token=1, limits=replace(limits, max_bypass=2))
    assert [g.rows for g in relaxed] == [(0, 3), (1, 4), (2,)]
    assert relaxed[-1].bypasses == (2,)


def test_protected_row_can_join_the_anchor_before_a_better_match():
    limits = PrefillLimits(100, max_batch_size=2, max_bypass=1)
    groups = plan_prefill([8, 9, 10, 8, 9], bytes_per_token=1, limits=limits)
    assert [g.rows for g in groups] == [(0, 3), (1, 2), (4,)]
    assert groups[1].bypasses == (1, 1)


@pytest.mark.parametrize("kv, tokens, expected", [
    (30, 10, [(0, 1)]),
    (29, None, [(0,), (1,)]),
    (30, 9, [(0,), (1,)]),
])
def test_budgets_apply_to_physical_tokens_including_padding(kv, tokens, expected):
    limits = PrefillLimits(kv, max_padded_tokens=tokens)
    groups = plan_prefill([4, 5], bytes_per_token=3, limits=limits)
    assert [g.rows for g in groups] == expected


@pytest.mark.parametrize("limits, budget", [
    (PrefillLimits(29, lookahead=1), "max_kv_bytes"),
    (PrefillLimits(300, max_padded_tokens=9, lookahead=1), "max_padded_tokens"),
])
def test_infeasible_tail_fails_before_any_group_is_built(limits, budget):
    with patch("coai.harness.kv.prefill_plan.PrefillGroup") as group:
        with pytest.raises(ValueError, match=f"Request 3.*{budget}"):
            plan_prefill([1, 2, 3, 10], bytes_per_token=3, limits=limits)
        group.assert_not_called()


@pytest.mark.parametrize("field", [
    "max_kv_bytes", "max_batch_size", "max_padded_tokens", "lookahead", "max_bypass",
])
def test_limit_types_and_bounds(field):
    invalid = [True, False, -1, 1.0, "2"]
    if field != "max_bypass":
        invalid.append(0)
    if field != "max_padded_tokens":
        invalid.append(None)
    for value in invalid:
        with pytest.raises(ValueError, match=field):
            replace(PrefillLimits(100), **{field: value})


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0, "2", None])
def test_length_and_byte_types_and_bounds(value):
    limits = PrefillLimits(100)
    with pytest.raises(ValueError, match="lengths"):
        plan_prefill([2, value], bytes_per_token=1, limits=limits)
    with pytest.raises(ValueError, match="bytes_per_token"):
        plan_prefill([], bytes_per_token=value, limits=limits)


def test_reject_invalid_containers():
    for lengths in (None, 1, "123", b"123", {1, 2}, iter([1])):
        with pytest.raises(TypeError, match="lengths"):
            plan_prefill(lengths, bytes_per_token=1, limits=PrefillLimits(1))
    with pytest.raises(TypeError, match="limits"):
        plan_prefill([], bytes_per_token=1, limits=None)


def test_large_integer_sizes_and_budgets_are_exact():
    width = 2**100 + 1
    cost = 2 * width * 7
    limits = PrefillLimits(cost, max_batch_size=width, lookahead=width)
    groups = plan_prefill([width, width - 1], bytes_per_token=7, limits=limits)
    assert groups == (PrefillGroup((0, 1), width, 2 * width - 1, 2 * width, cost, (0, 0)),)
    tight = replace(limits, max_kv_bytes=cost - 1)
    assert len(plan_prefill([width, width - 1], bytes_per_token=7, limits=tight)) == 2


def test_replay_random_queues_against_service_history():
    rng = Random(183)
    for _ in range(100):
        lengths = [rng.choice((1, 2, 7, 8, 9, 32, 64)) for _ in range(rng.randrange(1, 50))]
        unit = rng.randrange(1, 10)
        limits = PrefillLimits(
            max_kv_bytes=rng.randrange(64 * unit, 512 * unit),
            max_batch_size=rng.randrange(1, 9),
            max_padded_tokens=rng.choice((None, 64, 120, 256)),
            lookahead=rng.randrange(1, 17),
            max_bypass=rng.randrange(5),
        )
        plan = plan_prefill(lengths, bytes_per_token=unit, limits=limits)
        assert plan == plan_prefill(lengths, bytes_per_token=unit, limits=limits)
        pending = list(range(len(lengths)))
        done = []
        for group in plan:
            assert 1 <= len(group.rows) <= limits.max_batch_size
            assert group.rows[0] == pending[0]
            visible = pending[:limits.lookahead]
            assert group.rows == tuple(row for row in visible if row in group.rows)
            # Count inversions from the completed history independently of
            # how the planner maintains the pending window.
            assert group.bypasses == tuple(sum(old > row for old in done) for row in group.rows)
            assert max(group.bypasses) <= limits.max_bypass
            sizes = [lengths[row] for row in group.rows]
            assert group.width == max(sizes)
            assert group.valid_tokens == sum(sizes)
            assert group.padded_tokens == len(sizes) * max(sizes)
            assert group.kv_bytes == group.padded_tokens * unit <= limits.max_kv_bytes
            if limits.max_padded_tokens is not None:
                assert group.padded_tokens <= limits.max_padded_tokens
            done.extend(group.rows)
            for row in group.rows:
                pending.remove(row)
        assert not pending


def test_large_queue_with_small_window():
    lengths = [3, 50] * 50_000
    limits = PrefillLimits(100, max_batch_size=2, lookahead=3)
    groups = plan_prefill(lengths, bytes_per_token=1, limits=limits)
    assert len(groups) == 50_000
    assert groups[-1].rows == (99_997, 99_999)
    assert sum(g.padded_tokens for g in groups) == sum(lengths)
