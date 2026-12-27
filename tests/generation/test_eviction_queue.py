"""Stress priority updates, exact candidate deletion and clock semantics."""

from dataclasses import dataclass
import gc
import random
import weakref

import pytest

from coai.generation.prefix.eviction import LeafPolicy, RankedQueue, RecencyQueue


@dataclass(eq=False)
class Key:
    index: int


def test_mutable_priority_matches_an_exhaustive_oracle():
    rng = random.Random(3521)
    queue = RankedQueue()
    pool = [Key(i) for i in range(97)]
    expected = {}
    for step in range(8000):
        key = rng.choice(pool)
        if step % 1301 == 0:
            queue.clear()
            expected.clear()
        elif rng.random() < 0.34:
            queue.discard(key)
            expected.pop(key, None)
        else:
            priority = (rng.randrange(4), rng.randrange(6), key.index)
            expected[key] = priority
            queue.touch(key, priority)
        assert len(queue) == len(queue._index) == len(expected)
        if expected:
            assert queue.first() is min(expected, key=expected.get)
        if step % 37 == 0:
            for pos, (rank, item) in enumerate(queue._heap):
                assert queue._index[item] == pos
                assert rank == expected[item]
                if pos:
                    assert queue._heap[(pos - 1) // 2][0] <= rank


@pytest.mark.parametrize("queue_type", (RankedQueue, RecencyQueue))
def test_hot_updates_and_discard_keep_no_stale_owner(queue_type):
    queue = queue_type()
    cold, hot = Key(1), Key(2)
    queue.touch(cold, (0,))
    owner = weakref.ref(hot)
    for step in range(10000):
        queue.touch(hot, (step,))
    assert len(queue) == 2
    queue.discard(hot)
    del hot
    gc.collect()
    assert owner() is None and queue.first() is cold
    queue.discard(cold)
    assert not queue


def test_equal_priorities_never_compare_unorderable_keys():
    queue = RankedQueue()
    expected = {Key(i) for i in range(20)}
    for key in expected:
        queue.touch(key, (0,))
    while queue:
        item = queue.first()
        expected.remove(item)
        queue.discard(item)
    assert not expected


def test_trim_does_not_reduce_the_tail_budget():
    policy = LeafPolicy("tlru", 8, 2)
    # A history of 12 with a two-token prediction must keep six tokens.
    # The middle edge [4, 8) straddles that boundary and cannot be split.
    chain = []
    for end in (4, 8, 12):
        node = Key(end)
        node.parent = chain[-1] if chain else None
        node.stop = end
        node.access = policy.insert(12)
        chain.append(node)
    assert [policy.rank(n)[0] for n in chain] == [1, 1, 0]
    policy.visit(chain[:2], 8)
    assert policy.rank(chain[1])[0] == 1
    policy.visit(chain, 20)
    assert policy.rank(chain[-1])[0] == 1
    assert [n.access.hits for n in chain] == [2, 2, 1]


@pytest.mark.parametrize("name,threshold,estimate", [
    ("lru", 0, 0), ("fifo", None, 1), ("lfu", None, False), ("tlru", None, 0),
    ("tlru", True, 0), ("tlru", 5, -1), ("tlru", -1, 1), ("unknown", None, 0),
])
def test_invalid_options(name, threshold, estimate):
    with pytest.raises(ValueError):
        LeafPolicy(name, threshold, estimate)
