"""Verify hybrid prompt replay bounds against exhaustive checkpoint placement."""

from itertools import accumulate, product

import pytest

from coai.generation import HybridCheckpointPlan, plan_hybrid_checkpoints


def exhaustive(lengths):
    """Score every subset of internal boundaries using a direct replay simulation."""
    for flags in product((False, True), repeat=len(lengths) - 1):
        chosen = [i for i, keep in enumerate((*flags, True), 1) if keep]
        replay = worst = 0
        for i, width in enumerate(lengths, 1):
            replay = 0 if i in chosen else replay + width
            worst = max(worst, replay)
        yield worst, len(chosen)


@pytest.mark.parametrize("n", range(1, 8))
def test_small_irregular_streams_match_every_possible_schedule(n):
    for lengths in product((2, 7), repeat=n):
        candidates = tuple(exhaustive(lengths))
        for limit in (0, 1, 2, 6, 7, 9, 16, 90):
            for capacity in (1, 2, 3, n, None):
                plan = plan_hybrid_checkpoints(iter(lengths), max_replay_tokens=limit,
                                               max_checkpoints=capacity)
                feasible = [(max(w, limit), count) for w, count in candidates
                            if capacity is None or count <= capacity]
                expected = min(feasible)
                assert isinstance(plan, HybridCheckpointPlan)
                assert (max(limit, plan.worst_replay_tokens), len(plan.ends)) == expected
                assert plan.ends[-1] == n and tuple(sorted(set(plan.ends))) == plan.ends
                assert plan.relaxed == (expected[0] > limit)
                assert plan.requested_replay_tokens == limit
                stops = tuple(accumulate(lengths))
                assert tuple(stops[i - 1] for i in plan.ends) == plan.tokens
                assert max(i - max([0] + [s for s in plan.tokens if s <= i])
                           for i in stops) == plan.worst_replay_tokens


def test_fixed_text_and_large_atomic_media_have_different_interval_semantics():
    assert plan_hybrid_checkpoints([16] * 9, max_replay_tokens=48).tokens == (64, 128, 144)
    plan = plan_hybrid_checkpoints([3, 1000, 4, 1, 7, 3], max_replay_tokens=4)
    assert plan.tokens == (1003, 1008, 1015, 1018)
    assert plan.worst_replay_tokens == 4
    assert plan_hybrid_checkpoints([10**20], max_replay_tokens=0).worst_replay_tokens == 0


def test_long_paths_use_no_recursion_or_position_sized_arrays():
    plan = plan_hybrid_checkpoints([16] * 65536, max_replay_tokens=31, max_checkpoints=4)
    assert plan.tokens == (262144, 524288, 786432, 1048576)
    assert plan.worst_replay_tokens == 262144 - 16


@pytest.mark.parametrize("lengths", [[], [1, 0], [False], [3.0], [-1]])
def test_require_complete_positive_blocks(lengths):
    with pytest.raises(ValueError, match="block_lengths"):
        plan_hybrid_checkpoints(lengths, max_replay_tokens=1)


@pytest.mark.parametrize("key,bad", [
    ("max_replay_tokens", None), ("max_replay_tokens", True), ("max_replay_tokens", -1),
    ("max_replay_tokens", 4.0), ("max_checkpoints", False), ("max_checkpoints", 0),
    ("max_checkpoints", -1), ("max_checkpoints", 2.0),
])
def test_require_integer_bounds(key, bad):
    with pytest.raises(ValueError, match=key):
        plan_hybrid_checkpoints([4, 4], **{"max_replay_tokens": 2, key: bad})
