"""Check fixed recurrent payloads against independent attention-only plans."""

import itertools

import pytest

from coai.inference import plan_ragged, plan_repack


@pytest.mark.parametrize("policy", ("individual", "padded", "bucket"))
def test_hybrid_planning_deducts_fixed_payload_exactly_once(policy):
    lengths = (3, 17, 5, 9)
    fixed, token = 811, 37
    for extra in range(0, 36):
        slots = sum(lengths) + 4 * 5 + extra
        budget = slots * token + len(lengths) * fixed
        args = dict(bytes_per_token=token, reserve_tokens=5, policy=policy)
        if policy == "padded" and slots < 4 * (17 + 5):
            with pytest.raises(ValueError, match="max_kv_bytes"):
                plan_ragged(lengths, bytes_per_row=fixed, max_kv_bytes=budget, **args)
            continue
        plan = plan_ragged(lengths, bytes_per_row=fixed, max_kv_bytes=budget, **args)
        dense = plan_ragged(lengths, max_kv_bytes=slots * token, **args)
        assert plan.groups == dense.groups
        assert plan.recurrent_bytes == 4 * fixed and plan.attention_bytes == dense.kv_bytes
        assert plan.kv_bytes == dense.kv_bytes + 4 * fixed
        assert plan.reserved_kv_bytes == plan.kv_bytes + 20 * token
        assert plan.reserved_kv_bytes <= budget


def test_forks_cross_both_byte_boundaries_after_dropping_parent_rows():
    token, fixed, resident = 43, 733, 513
    parent = 3 * fixed + (8 + 8 + 20) * token
    lengths = (4, 4, 5, 8)
    future = 4 * 3 * token
    base = resident + 4 * fixed + sum(lengths) * token
    for spare, overlap in itertools.product(range(-1, 12), repeat=2):
        args = dict(
            parent_rows=3, parent_kv_bytes=parent, bytes_per_row=fixed, bytes_per_token=token,
            resident_bytes=resident, reserve_tokens=3, max_kv_bytes=base + future + spare * token,
            max_overlap_kv_bytes=base + parent + overlap * token,
        )
        if min(spare, overlap) < 0:
            with pytest.raises(ValueError):
                plan_repack(lengths, **args)
            continue
        report = plan_repack(lengths, **args)
        oracle = plan_ragged(lengths, bytes_per_token=token,
                             max_kv_bytes=(sum(lengths) + min(spare, overlap)) * token)
        assert report.destination.groups == oracle.groups
        assert report.destination.recurrent_bytes == 4 * fixed
        assert report.minimum_overlap_kv_bytes == base + parent
        assert report.overlap_kv_bytes == resident + parent + 4 * fixed + oracle.kv_bytes
        assert report.reserved_kv_bytes == resident + 4 * fixed + oracle.kv_bytes + future


def test_recurrent_only_is_independent_of_physical_slots_and_reservation():
    state = (1 << 53) + 7
    args = dict(bytes_per_token=0, bytes_per_row=state, max_kv_bytes=3 * state, reserve_tokens=1 << 30)
    plan = plan_ragged([1, 2, 1000], **args)
    assert plan.padded_tokens == 3000 and plan.attention_bytes == 0
    assert plan.kv_bytes == plan.reserved_kv_bytes == 3 * state
    report = plan_repack([1, 1, 1], parent_rows=2, parent_kv_bytes=2 * state, **args)
    assert report.minimum_overlap_kv_bytes == report.overlap_kv_bytes == 5 * state
    with pytest.raises(ValueError, match="max_overlap_kv_bytes"):
        plan_repack([1, 1, 1], parent_rows=2, parent_kv_bytes=2 * state,
                    max_overlap_kv_bytes=5 * state - 1, **args)
    with pytest.raises(ValueError, match="max_kv_bytes"):
        plan_ragged([1, 2, 3, 4], **args)


@pytest.mark.parametrize("update", [
    {"parent_rows": None}, {"parent_rows": False}, {"parent_rows": 0}, {"bytes_per_row": -1},
    {"bytes_per_row": True}, {"parent_kv_bytes": 301}, {"parent_kv_bytes": 200},
    {"parent_kv_bytes": 204}, {"bytes_per_token": 0},
])
def test_invalid_parent_decomposition(update):
    args = dict(bytes_per_row=100, bytes_per_token=4, parent_rows=2, parent_kv_bytes=300,
                max_kv_bytes=1000)
    with pytest.raises(ValueError):
        plan_repack([1], **{**args, **update})
