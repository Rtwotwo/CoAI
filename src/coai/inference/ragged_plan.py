"""Plan rectangular prompt groups and the KV needed to repack them.

Related designs
---------------
Length bucketing to reduce padding
https://www.tensorflow.org/api_docs/python/tf/data/Dataset#bucket_by_sequence_length
Monge shortest paths, path swapping and parametric search (sections 3-4)
https://arxiv.org/abs/2408.00227
Separate token history from recurrent state in hybrid decoders
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
"""

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from numbers import Integral


@dataclass(frozen=True)
class RaggedGroup:
    """Original row indices and the maximum prompt length, before continuation."""

    rows: tuple[int, ...]
    width: int


@dataclass(frozen=True)
class RaggedPlan:
    """All rectangles stay live. Only reserved_kv_bytes includes future tokens."""

    lengths: tuple[int, ...]
    groups: tuple[RaggedGroup, ...]
    bytes_per_token: int
    max_kv_bytes: int
    reserve_tokens: int
    policy: str
    padded_tokens: int
    valid_tokens: int
    kv_bytes: int
    reserved_kv_bytes: int
    bytes_per_row: int = 0

    @property
    def recurrent_bytes(self) -> int:
        """Return fixed state for every live request, including each fork."""
        return self.bytes_per_row * len(self.lengths)

    @property
    def attention_bytes(self) -> int:
        """Return physical attention payload, excluding future slots."""
        return self.padded_tokens * self.bytes_per_token


@dataclass(frozen=True)
class RepackPlan:
    """KV totals during the copy and after the parent can be released.

    overlap_kv_bytes counts the full parent and the new rectangles.
    reserved_kv_bytes counts the new rectangles and their future tokens.
    Both include resident storage once. The minimum overlap assumes no
    destination padding, even if the chosen policy requires some.
    """

    destination: RaggedPlan
    parent_kv_bytes: int
    resident_bytes: int
    max_overlap_kv_bytes: int | None
    overlap_kv_bytes: int
    reserved_kv_bytes: int
    minimum_overlap_kv_bytes: int


def _integer(name: str, value: int, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        kind = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {kind} integer")
    # Do all accounting in Python integers, including for fixed-width inputs.
    return int(value)


def _penalized(widths: tuple[int, ...], limit: int, penalty: int) -> tuple[int, list[int]]:
    """Minimize padded slots + penalty * group count, preferring fewer groups.

    For a group [i, j), the candidate is cost[i] + (j-i)*widths[j-1] + penalty.
    As j grows a later start can only gain on an earlier one, and expires
    later. Thus the earliest minimizing start is nondecreasing. By induction
    the group counts along these earliest parents are also nondecreasing,
    so choosing the earliest tied start always minimizes the count.
    """
    n = len(widths)
    cost = [0] * (n + 1)
    parent = [0] * (n + 1)
    # Each entry is (start, first zero-based final row it wins). Each start
    # enters and leaves at most once, with O(log(limit + 1)) work per change.
    choices: deque[tuple[int, int]] = deque()
    for row, width in enumerate(widths):
        while choices:
            old, first = choices[-1]
            # Start 'row' wins strictly above this width, or as soon as
            # 'old' hits the batch limit, whichever comes first.
            threshold = (cost[row] - cost[old]) // (row - old)
            switch = bisect_right(widths, threshold, row, min(n, old + limit))
            if switch > first:
                break
            choices.pop()
        else:
            switch = row
        choices.append((row, switch))
        while len(choices) > 1 and choices[1][1] <= row:
            choices.popleft()
        start = choices[0][0]
        parent[row + 1] = start
        cost[row + 1] = cost[start] + (row + 1 - start) * width + penalty

    cuts = [n]
    while cuts[-1]:
        cuts.append(parent[cuts[-1]])
    cuts.reverse()
    return cost[n] - penalty * (len(cuts) - 1), cuts


def _bucket_cuts(widths: tuple[int, ...], limit: int, capacity: int) -> list[int]:
    """Find the fewest affordable groups, then their least possible slot cost.

    Let F(k) be the minimum slot cost for k groups. To see that F is convex,
    align cuts A[i] of a shorter plan with B[i+r] of a longer one, for any
    intermediate target count len(A)-1+r. At the first A[i] >= B[i+r], the
    two groups [a,d) and [b,c) satisfy a <= b < c <= d. Swap tails to make
    [a,c) and [b,d). Both fit the row limit and their combined cost drops by
    (b-a)*(widths[d-1]-widths[c-1]) >= 0. Applying this to optimal plans for
    k-1 and k+1 with r=1 gives 2*F(k) <= F(k-1)+F(k+1).

    Hence removing successive groups costs nondecreasing integral amounts.
    A penalty p removes exactly the groups costing at most p, including
    ties. Search for the first penalty whose resulting plan is too large.
    """
    # Each group's padding is at most (limit-1) times its length span.
    # The spans do not overlap, so high forces the smallest possible count.
    low = 0
    high = (limit - 1) * (widths[-1] - widths[0]) + 1
    slots, few = _penalized(widths, limit, high)
    if slots <= capacity:
        return few
    cheap, many = _penalized(widths, limit, low)
    if cheap == capacity:
        return many
    while high - low > 1 and len(many) - len(few) > 1:
        mid = (low + high) // 2
        slots, cuts = _penalized(widths, limit, mid)
        if slots <= capacity:
            low, cheap, many = mid, slots, cuts
        else:
            high, few = mid, cuts

    if len(many) == len(few) + 1:
        return many
    # Adjacent penalties can skip several counts. Each skipped removal
    # costs exactly high, so both paths are optimal at high. The swap above
    # must preserve optimality of both paths and realizes the desired count.
    remove = (capacity - cheap) // high
    if not remove:
        return many
    extra = len(many) - len(few) - remove
    pivot = next(i for i, end in enumerate(few) if end >= many[i + extra])
    return many[:pivot + extra] + few[pivot:]


def plan_ragged(
    lengths: Sequence[int], *, bytes_per_token: int, max_kv_bytes: int,
    reserve_tokens: int = 0, max_batch_size: int = 8, policy: str = "bucket",
    bytes_per_row: int = 0,
) -> RaggedPlan:
    """Plan a nonempty set of prompts under one cumulative KV allowance.

    Individual and padded preserve input order in singleton groups and one
    rectangle respectively. Bucket minimizes (group count, padded tokens).
    Every row reserves the same suffix, independent of its group.
    bytes_per_row covers the fixed recurrent matrix and convolution
    history once per row. Padding and future positions add attention
    bytes only. A recurrent-only model can use zero bytes_per_token.

    Contiguous groups suffice after stable length sorting. Order any feasible
    groups by maximum length and keep their sizes. At every cumulative size
    the original groups already contain that many rows no longer than the
    current maximum. Refilling them in sorted order therefore cannot raise
    any maximum, slot cost or byte cost.

    The bucket DP uses O(n) space. After sorting, each pass costs O(n log(B+1))
    for row limit B, with logarithmically many passes in the padding bound.
    """
    if not isinstance(lengths, Sequence) or isinstance(lengths, (str, bytes, bytearray)):
        raise TypeError("lengths must be a sequence of integers")
    lengths = tuple(_integer(f"lengths[{i}]", value) for i, value in enumerate(lengths))
    if not lengths:
        raise ValueError("lengths must be nonempty")
    bytes_per_row = _integer("bytes_per_row", bytes_per_row, allow_zero=True)
    bytes_per_token = _integer("bytes_per_token", bytes_per_token, allow_zero=bytes_per_row > 0)
    max_kv_bytes = _integer("max_kv_bytes", max_kv_bytes)
    reserve_tokens = _integer("reserve_tokens", reserve_tokens, allow_zero=True)
    max_batch_size = _integer("max_batch_size", max_batch_size)
    if not isinstance(policy, str) or policy not in ("bucket", "individual", "padded"):
        raise ValueError("policy must be 'bucket', 'individual' or 'padded'")

    n = len(lengths)
    valid = sum(lengths)
    reserve = n * reserve_tokens
    fixed = n * bytes_per_row
    if fixed > max_kv_bytes:
        raise ValueError("Recurrent states alone exceed max_kv_bytes")
    # The fixed charge is invariant under regrouping. For a purely
    # recurrent stack, every padding choice has identical payload.
    capacity = ((max_kv_bytes - fixed) // bytes_per_token - reserve
                if bytes_per_token else n * max(lengths))
    if valid > capacity:
        raise ValueError("Combined prompts and continuation reserve exceed max_kv_bytes")

    if policy == "individual":
        groups = tuple(RaggedGroup((i,), width) for i, width in enumerate(lengths))
    elif policy == "padded":
        if n > max_batch_size:
            raise ValueError("One padded group exceeds max_batch_size")
        width = max(lengths)
        if n * width > capacity:
            raise ValueError("Padded prompts and continuation reserve exceed max_kv_bytes")
        groups = (RaggedGroup(tuple(range(n)), width),)
    else:
        order = tuple(sorted(range(n), key=lengths.__getitem__))
        widths = tuple(lengths[i] for i in order)
        cuts = _bucket_cuts(widths, min(n, max_batch_size), capacity)
        groups = tuple(RaggedGroup(order[i:j], widths[j - 1]) for i, j in pairwise(cuts))

    padded = sum(len(group.rows) * group.width for group in groups)
    return RaggedPlan(
        lengths=lengths, groups=groups, bytes_per_token=bytes_per_token,
        max_kv_bytes=max_kv_bytes, reserve_tokens=reserve_tokens, policy=policy,
        padded_tokens=padded, valid_tokens=valid, kv_bytes=fixed + padded * bytes_per_token,
        reserved_kv_bytes=fixed + (padded + reserve) * bytes_per_token, bytes_per_row=bytes_per_row,
    )


def plan_repack(
    lengths: Sequence[int], *, parent_kv_bytes: int, bytes_per_token: int, max_kv_bytes: int,
    max_overlap_kv_bytes: int | None = None, resident_bytes: int = 0,
    reserve_tokens: int = 0, max_batch_size: int = 8, policy: str = "bucket",
    bytes_per_row: int = 0, parent_rows: int | None = None,
) -> RepackPlan:
    """Plan a copy from a live parent into new rectangular groups.

    Supply visible lengths in destination order, repeating a length for
    each copy of a row. The parent size includes all physical KV, including
    padding and dropped rows. Report resident storage separately.
    With fixed recurrent state, supply the original parent_rows count
    before drops or forks. Each destination row receives a private copy.

    The parent and the destination must each fit alongside resident storage
    under max_kv_bytes. Only the destination reserves future tokens. The
    optional overlap limit covers both sets of rectangles and resident KV
    during the copy, before any future tokens are allocated.

    Bucket minimizes group count, then padded tokens, subject to both limits.
    Individual and padded keep their fixed layouts.
    """
    parent_kv_bytes = _integer("parent_kv_bytes", parent_kv_bytes)
    bytes_per_row = _integer("bytes_per_row", bytes_per_row, allow_zero=True)
    bytes_per_token = _integer("bytes_per_token", bytes_per_token, allow_zero=bytes_per_row > 0)
    if bytes_per_row and parent_rows is None:
        raise ValueError("Supply parent_rows when the parent includes recurrent state")
    if parent_rows is not None:
        parent_rows = _integer("parent_rows", parent_rows)
    max_kv_bytes = _integer("max_kv_bytes", max_kv_bytes)
    resident_bytes = _integer("resident_bytes", resident_bytes, allow_zero=True)
    if max_overlap_kv_bytes is not None:
        max_overlap_kv_bytes = _integer("max_overlap_kv_bytes", max_overlap_kv_bytes)
    columns = parent_kv_bytes - (parent_rows or 0) * bytes_per_row
    if bytes_per_token:
        if columns < (parent_rows or 1) * bytes_per_token or columns % bytes_per_token:
            raise ValueError("parent_kv_bytes must cover fixed state and complete bytes_per_token slots")
    elif columns:
        raise ValueError("parent_kv_bytes must equal parent_rows * bytes_per_row for recurrent-only state")
    live = parent_kv_bytes + resident_bytes
    if live > max_kv_bytes:
        raise ValueError("parent_kv_bytes and resident_bytes together exceed max_kv_bytes")

    active = max_kv_bytes - resident_bytes
    destination = plan_ragged(
        lengths, bytes_per_token=bytes_per_token, bytes_per_row=bytes_per_row, max_kv_bytes=active,
        reserve_tokens=reserve_tokens, max_batch_size=max_batch_size, policy=policy,
    )
    minimum_overlap = live + destination.recurrent_bytes + destination.valid_tokens * bytes_per_token
    if max_overlap_kv_bytes is not None and live + destination.kv_bytes > max_overlap_kv_bytes:
        if policy != "bucket" or minimum_overlap > max_overlap_kv_bytes:
            raise ValueError("Parent, destination and resident KV exceed max_overlap_kv_bytes")

        # The first plan fits after the copy, so the copy limit is tighter.
        # Add back the future bytes that plan_ragged deducts before grouping.
        future = destination.reserved_kv_bytes - destination.kv_bytes
        tighter = plan_ragged(
            destination.lengths, bytes_per_token=bytes_per_token, bytes_per_row=bytes_per_row,
            max_kv_bytes=max_overlap_kv_bytes - live + future,
            reserve_tokens=destination.reserve_tokens, max_batch_size=max_batch_size, policy=policy,
        )
        # Once the parent is released, the full active allowance applies.
        destination = replace(tighter, max_kv_bytes=active)

    return RepackPlan(
        destination=destination, parent_kv_bytes=parent_kv_bytes, resident_bytes=resident_bytes,
        max_overlap_kv_bytes=max_overlap_kv_bytes, overlap_kv_bytes=live + destination.kv_bytes,
        reserved_kv_bytes=resident_bytes + destination.reserved_kv_bytes,
        minimum_overlap_kv_bytes=minimum_overlap,
    )
