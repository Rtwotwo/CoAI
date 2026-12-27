"""Plan rectangular prefill batches from image and text token counts on the host."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PrefillLimits:
    """Per-group budgets and queue policy. The oldest row counts toward lookahead."""

    max_kv_bytes: int
    max_batch_size: int = 8
    max_padded_tokens: int | None = None
    lookahead: int = 16
    max_bypass: int = 2

    def __post_init__(self) -> None:
        _positive("max_kv_bytes", self.max_kv_bytes)
        _positive("max_batch_size", self.max_batch_size)
        if self.max_padded_tokens is not None:
            _positive("max_padded_tokens", self.max_padded_tokens)
        _positive("lookahead", self.lookahead)
        if type(self.max_bypass) is not int or self.max_bypass < 0:
            raise ValueError("max_bypass must be a nonnegative integer")


@dataclass(frozen=True)
class PrefillGroup:
    """Input rows in arrival order and the cost of their full padded rectangle.

    Each bypass count records how many younger rows ran in earlier groups.
    Rows served together never bypass one another.
    """

    rows: tuple[int, ...]
    width: int
    valid_tokens: int
    padded_tokens: int
    kv_bytes: int
    bypasses: tuple[int, ...]


@dataclass
class _Pending:
    row: int
    length: int
    bypasses: int = 0


def _select(window: list[_Pending], limits: PrefillLimits, capacity: int) -> set[int]:
    """Start with the oldest row and greedily minimize additional padding."""
    selected = {window[0].row}
    width = window[0].length
    while len(selected) < min(limits.max_batch_size, len(window)):
        size = len(selected)
        max_width = capacity // (size + 1)
        if width > max_width:
            break

        best = None
        best_padding = capacity + 1
        younger_selected = size
        for item in window:
            if item.row in selected:
                younger_selected -= 1
                continue

            if item.length <= max_width:
                # A wider candidate stretches every selected row. A shorter
                # candidate only needs padding on its own row.
                delta = item.length - width
                padding = size * delta if delta > 0 else -delta
                # In packing mode, split extreme sizes when the extra padding
                # exceeds the shorter width. FIFO fills every feasible prefix.
                similar = padding <= min(width, item.length)
                if padding < best_padding and (similar or limits.max_bypass == 0):
                    best = item
                    best_padding = padding
                    if padding == 0:
                        break

            # Selected rows still to the right would each pass this row if
            # it stayed behind. A protected row is eligible, but blocks all
            # younger candidates until it joins the group.
            if item.bypasses + younger_selected >= limits.max_bypass:
                break

        if best is None:
            break
        selected.add(best.row)
        width = max(width, best.length)
    return selected


def plan_prefill(
    lengths: Sequence[int], *, bytes_per_token: int, limits: PrefillLimits,
) -> tuple[PrefillGroup, ...]:
    """Plan one queue without modifying it or allocating any token storage.

    Freeze the visible prefix for each group and break padding ties by arrival.
    A zero bypass bound fills contiguous FIFO groups. Otherwise, a candidate
    can add at most the shorter of its own length and the current width in
    padding. Planning takes linear time for fixed lookahead and keeps only
    the visible window of pending requests.
    """
    if not isinstance(limits, PrefillLimits):
        raise TypeError("limits must be a PrefillLimits instance")
    if not isinstance(lengths, Sequence) or isinstance(lengths, (str, bytes, bytearray)):
        raise TypeError("lengths must be a sequence of integers")
    _positive("bytes_per_token", bytes_per_token)

    # Check every singleton before dispatch. Integer division keeps both
    # budgets exact even for a partial token's worth of spare KV bytes.
    kv_tokens = limits.max_kv_bytes // bytes_per_token
    capacity = kv_tokens if limits.max_padded_tokens is None else min(kv_tokens, limits.max_padded_tokens)
    for row, length in enumerate(lengths):
        _positive(f"lengths[{row}]", length)
        if length > capacity:
            budget = "max_kv_bytes" if length > kv_tokens else "max_padded_tokens"
            raise ValueError(f"Request {row} alone exceeds {budget}")

    source = enumerate(lengths)
    window_size = min(limits.lookahead, len(lengths))
    window: list[_Pending] = []
    groups = []
    while True:
        available = islice(source, window_size - len(window))
        window.extend(_Pending(row, length) for row, length in available)
        if not window:
            return tuple(groups)

        selected = _select(window, limits, capacity)
        served = []
        waiting = []
        for item in window:
            if item.row in selected:
                served.append(item)
            else:
                # Only younger rows in the final group count as overtakes.
                item.bypasses += len(selected) - len(served)
                waiting.append(item)
        window = waiting

        width = max(item.length for item in served)
        padded = width * len(served)
        groups.append(PrefillGroup(
            rows=tuple(item.row for item in served),
            width=width,
            valid_tokens=sum(item.length for item in served),
            padded_tokens=padded,
            kv_bytes=padded * bytes_per_token,
            bypasses=tuple(item.bypasses for item in served),
        ))
