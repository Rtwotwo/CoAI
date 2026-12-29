"""Plan bounded batches of unequal uncached prompt suffixes.

RadixAttention motivates matching complete paths before scheduling work.
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/

The partition objective and the two independently padded axes are specific
to CoAI. A prefix hit consumes no decoder slots. The prefix tree retains
full history, including columns that a live window will later discard.
"""

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SuffixBatchConfig:
    """Bound the amount of new work per decoder call.

    max_forward_tokens counts all rectangular suffix slots, including
    padding. max_rows caps batch size. max_padding_fraction limits the
    fraction of unused suffix slots per call. In addition, the padded
    history plus the padded suffix cannot exceed the model's context.

    A single suffix must fit the token budget. Complete hits bypass these
    limits because they never enter a decoder forward. Vision projection
    and KV storage are separate allocations from the query budget.

    max_prefix_kv_bytes opts into one shared FP32 history tile across
    layers. It caps the matched KV staging tensor only. New projections,
    attention reductions, live results and persistent tree storage have
    separate lifetimes. None selects the existing dense-history path.
    """

    max_forward_tokens: int = 4096
    max_rows: int = 32
    max_padding_fraction: float = 0.25
    max_prefix_kv_bytes: int | None = None

    def __post_init__(self):
        for name in ("max_forward_tokens", "max_rows"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        limit = self.max_prefix_kv_bytes
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_prefix_kv_bytes must be a positive integer or None")
        value = self.max_padding_fraction
        if type(value) not in (float, int) or not 0 <= value < 1:
            raise ValueError("max_padding_fraction must lie in [0, 1)")


@dataclass(frozen=True)
class SuffixGroup:
    """One rectangular attention call, using indices from the original batch."""

    rows: tuple[int, ...]
    history: int
    width: int
    tokens: int
    prefix_tile: int | None = None
    prefix_kv_bytes: int = 0

    @property
    def slots(self) -> int:
        return self.width * len(self.rows)

    @property
    def attention_cells(self) -> int:
        """Upper bound per query head before causal and local exclusions."""
        return (self.history + self.width) * self.slots


@dataclass(frozen=True)
class SuffixBatchPlan:
    """Public, tensor-free record of the work done by the grouped path."""

    hits: tuple[int, ...]
    groups: tuple[SuffixGroup, ...]

    @property
    def prefix_workspace_bytes(self) -> int | None:
        """Largest scheduled history tile, or None for legacy dense-history calls."""
        if any(g.prefix_tile is None and g.history for g in self.groups):
            return None
        return max((g.prefix_kv_bytes for g in self.groups), default=0)

    @property
    def forward_tokens(self) -> int:
        return sum(group.slots for group in self.groups)

    @property
    def padding_tokens(self) -> int:
        return sum(group.slots - group.tokens for group in self.groups)


def plan_suffix_batches(
    lengths: Sequence[int], matched: Sequence[int], *, context: int, config: SuffixBatchConfig,
    prefix_column_bytes: int | None = None, history_limit: int | None = None,
) -> SuffixBatchPlan:
    """Minimize forwards and then rectangular attention work over sorted intervals.

    Sort by the number of uncached queries, then by history length. Dynamic
    programming considers every legal contiguous interval of this ordering.
    Equal costs prefer the partition with fewer padded queries. A new row
    may improve the padding fraction, so only monotone constraints prune the
    search. Work is O(n log n + n * max_rows), with O(n) auxiliary storage.
    """
    if not isinstance(config, SuffixBatchConfig):
        raise TypeError("Expected a SuffixBatchConfig")
    if type(context) is not int or context < 1 or not lengths or len(lengths) != len(matched):
        raise ValueError("Supply aligned nonempty lengths and a positive context limit")
    budget = config.max_prefix_kv_bytes
    if history_limit is not None and (type(history_limit) is not int or history_limit < 0):
        raise ValueError("Invalid maximum readable history")
    if budget is not None and (type(prefix_column_bytes) is not int or prefix_column_bytes < 1):
        raise ValueError("A byte budget requires prefix_column_bytes per row and layer")
    missing, hits = [], []
    for index, (total, prefix) in enumerate(zip(lengths, matched, strict=True)):
        if (type(total) is not int or type(prefix) is not int or
                not 0 <= prefix <= total <= context or total < 1):
            raise ValueError("Invalid physical prompt or matched length")
        if prefix == total:
            hits.append(index)
        elif total - prefix > config.max_forward_tokens:
            raise ValueError(f"Row {index} has a suffix exceeding max_forward_tokens")
        elif prefix and history_limit != 0 and budget is not None and prefix_column_bytes > budget:
            raise ValueError("max_prefix_kv_bytes cannot fit one historical key/value column")
        else:
            missing.append((total - prefix, prefix, index))
    missing.sort()
    costs = [(0, 0, 0)]
    previous = []
    for end in range(1, len(missing) + 1):
        width = missing[end - 1][0]
        history = tokens = 0
        best = choice = None
        for start in range(end - 1, max(-1, end - config.max_rows - 1), -1):
            size, prefix, _ = missing[start]
            history = max(prefix, history)
            tokens += size
            slots = width * (end - start)
            if slots > config.max_forward_tokens or history + width > context:
                break
            if history and history_limit != 0 and budget is not None and (end - start) * prefix_column_bytes > budget:
                break
            if (slots - tokens) / slots > config.max_padding_fraction:
                continue
            calls, cells, padding = costs[start]
            score = (calls + 1, cells + slots * (history + width), padding + slots - tokens)
            if best is None or score < best:
                best, choice = score, (start, history, tokens)
        # A singleton is always feasible after the row-level validation.
        costs.append(best)
        previous.append(choice)
    groups = []
    end = len(missing)
    while end:
        start, history, tokens = previous[end - 1]
        rows = tuple(index for _, _, index in missing[start:end])
        tile, nbytes = None, 0
        if budget is not None:
            column = len(rows) * prefix_column_bytes
            available = history if history_limit is None else min(history_limit, history)
            tile = min(available, budget // column)
            nbytes = tile * column
        groups.append(SuffixGroup(rows, history, missing[end - 1][0], tokens, tile, nbytes))
        end = start
    return SuffixBatchPlan(tuple(hits), tuple(reversed(groups)))
