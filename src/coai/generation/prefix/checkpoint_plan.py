"""Plan restore points on a path of indivisible text and media blocks.

Related state-tracking and prefix reuse designs
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/

CoAI uses a block-aware replay objective for prompt edits. This planner
does not assume a fixed prefill chunk size or control decode-time state
tracking in other engines. It never needs the pixels, cache keys or model.
"""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Iterable


@dataclass(frozen=True)
class CheckpointBatch:
    """Visible token accounting for one logical batch, possibly split into buckets.

    The offsets count earlier rows in execution order. No padding, decode
    reserve or request identities participate in this allocation.
    """

    rows: int
    tokens: int
    offset: int = 0

    def __post_init__(self):
        if any(type(n) is not int for n in (self.rows, self.tokens, self.offset)) or not (
            1 <= self.rows <= self.tokens and 0 <= self.offset < self.tokens
        ):
            raise ValueError("Invalid checkpoint batch totals or token offset")

    def capacity(self, length, limit, column, snapshot, pinned, start):
        """Keep a terminal for each cold row before distributing spare states.

        A path with n tokens and k snapshots costs n * column + k * snapshot.
        On an empty store, reserve every row's columns and one terminal
        before dividing spare snapshots in proportion to visible lengths.
        Differencing rounded cumulative allocations preserves the integer
        sum across bucket boundaries. Shared edges can reduce actual cost.

        Already-pinned ancestors cannot be moved. If they exhaust the
        row's share, still try to retain its endpoint within the real cap.
        Under pressure this does not guarantee simultaneous residency.
        """
        if not 0 < length <= self.tokens - self.offset:
            raise ValueError("Row exceeds the visible checkpoint batch token count")
        remaining = limit - pinned - column * (length - start)
        possible = remaining // snapshot
        if self.rows == 1 or possible <= 1:
            return possible
        spare = max(0, (limit - self.tokens * column) // snapshot - self.rows)

        def share(position):
            return (spare * position + self.tokens // 2) // self.tokens

        extra = share(self.offset + length) - share(self.offset)
        ancestors = (pinned - start * column) // snapshot
        return min(possible, max(1, 1 + extra - ancestors))


@dataclass(frozen=True)
class HybridCheckpointPlan:
    """Immutable schedule relative to the last restorable prefix.

    Each entry in `ends` counts complete blocks, starting at one. The
    corresponding entry in `tokens` counts expanded positions. The last
    entry always covers the entire input. `worst_replay_tokens` counts
    only previously shared, complete blocks. A changed block is new work.
    """

    ends: tuple[int, ...]
    tokens: tuple[int, ...]
    requested_replay_tokens: int
    worst_replay_tokens: int

    @property
    def relaxed(self) -> bool:
        """Whether retaining the endpoint required a larger replay bound."""
        return self.worst_replay_tokens > self.requested_replay_tokens


def _schedule(stops: tuple[int, ...], bound: int, capacity: int | None):
    """Return the sparsest feasible schedule or None after exhausting capacity.

    From a saved position p, the first boundary beyond p + bound must
    have a checkpoint at or before it. Put the next one exactly there.
    Moving an earlier checkpoint up to this boundary cannot hurt any
    later match, and every earlier boundary was already within reach
    from p. Repeating the exchange proves minimal checkpoint count.

    The crossing block itself never needs replay at this boundary. It
    can therefore be much larger than the bound, as for a whole video.
    """
    ends = []
    start = 0
    while start < len(stops):
        if capacity is not None and len(ends) == capacity:
            return None
        origin = stops[start - 1] if start else 0
        first_over = bisect_right(stops, origin + bound, lo=start)
        start = min(first_over + 1, len(stops))
        ends.append(start)
    return tuple(ends)


def plan_hybrid_checkpoints(
    block_lengths: Iterable[int], *, max_replay_tokens: int, max_checkpoints: int | None = None,
) -> HybridCheckpointPlan:
    """Choose checkpoints for one suffix, including its terminal state.

    Args:
        block_lengths: Positive token counts of the unseen logical blocks.
            Each text block, image or temporal group must be indivisible.
        max_replay_tokens: Desired upper bound on shared tokens between a
            restored state and any common block boundary. Zero records all
            blocks. A bound of 48 with 16-token blocks saves every 64 tokens.
        max_checkpoints: Optional capacity for new snapshots, including the
            endpoint. If necessary, increase the replay bound by the smallest
            possible amount so that the full path fits. The caller must
            reserve the complete attention suffix before counting snapshots.

    Returns:
        A schedule minimizing the count at the requested bound, or at the
        smallest feasible relaxed bound. Existing ancestor snapshots are
        outside the plan. The result describes an admitted, resident path,
        not the latency of a future request after eviction.
    """
    if type(max_replay_tokens) is not int or max_replay_tokens < 0:
        raise ValueError("max_replay_tokens must be a nonnegative integer")
    if max_checkpoints is not None and (type(max_checkpoints) is not int or max_checkpoints < 1):
        raise ValueError("max_checkpoints must be a positive integer or None")
    lengths = tuple(block_lengths)
    if not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("block_lengths must contain positive integer token counts")
    stops = tuple(accumulate(lengths))
    ends = _schedule(stops, max_replay_tokens, max_checkpoints)
    if ends is None:
        # Feasibility is monotone. A single terminal state can cover the
        # path when the penultimate position is allowed to be replayed.
        low, high = max_replay_tokens + 1, stops[-2]
        while low < high:
            mid = (low + high) // 2
            if _schedule(stops, mid, max_checkpoints) is None:
                low = mid + 1
            else:
                high = mid
        ends = _schedule(stops, low, None)
    worst = origin = 0
    for end in ends:
        if end > 1:
            worst = max(worst, stops[end - 2] - origin)
        origin = stops[end - 1]
    return HybridCheckpointPlan(
        ends, tuple(stops[i - 1] for i in ends), max_replay_tokens, worst,
    )
