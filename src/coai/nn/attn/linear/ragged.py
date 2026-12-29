"""Length-grouped execution for masked recurrent token mixers.

The underlying gated delta rule is described in https://arxiv.org/abs/2412.06464.
The request packing strategy below is local to CoAI. It does not rely on
a CUDA extension or assume the only supported padding pattern is on the left.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ...cache import LayerCache


@dataclass(frozen=True)
class RecurrentGroup:
    """Rows with exactly the same number of visible suffix tokens."""

    rows: Tensor
    length: int


@dataclass(frozen=True)
class RecurrentBatch:
    """Immutable gather and scatter indices shared by every recurrent layer.

    Masked columns are *absent*, not observations of a zero vector. Running a
    causal convolution or a decaying recurrent scan on zero vectors would
    still shift its history or attenuate memory. Compact each row in time
    order before any projection, then batch equal lengths without padding.
    The plan only holds integer indices. Neither model activations nor any
    previous request's states are retained.

    With B rows and G distinct positive lengths the mixer is invoked G times
    instead of B times. The host reads the vector of lengths once during
    planning. Cached execution and backward recomputation reuse that plan.
    """

    batch: int
    width: int
    groups: tuple[RecurrentGroup, ...]
    tokens: Tensor
    restore: Tensor

    @classmethod
    def from_mask(cls, valid: Tensor) -> "RecurrentBatch":
        """Plan the suffix only. The caller handles any historical key mask."""
        if valid.ndim != 2 or not valid.numel() or valid.dtype != torch.bool:
            raise ValueError("Expected nonempty boolean [batch, suffix] visibility")
        batch, width = valid.shape
        lengths = valid.sum(dim=1).tolist()
        by_length = {}
        for index, size in enumerate(lengths):
            by_length.setdefault(size, []).append(index)
        order = torch.tensor(
            [row for rows in by_length.values() for row in rows],
            dtype=torch.long, device=valid.device,
        )
        parts = order.split([len(rows) for rows in by_length.values()])
        groups = tuple(RecurrentGroup(rows, size) for rows, size in zip(parts, by_length))
        # Give each invalid column its own slot after the valid prefix.
        # This keeps scatter destinations unique even in deterministic mode.
        flat = valid.index_select(0, order).flatten()
        ranks = flat.long().cumsum(0)
        physical = torch.arange(flat.numel(), device=valid.device)
        destinations = torch.where(flat, ranks - 1, sum(lengths) + physical - ranks)
        source = (order[:, None] * width + torch.arange(width, device=valid.device)).flatten()
        indices = torch.empty_like(source).scatter_(0, destinations, source)
        return cls(batch, width, groups, indices[:sum(lengths)], order.argsort())

    @property
    def dense(self) -> bool:
        """True when physical and recurrent sequence order already coincide."""
        return self.tokens.numel() == self.batch * self.width

    def run(self, mixer, inputs, *, previous, offset, use_cache, empty_state):
        """Apply a shape-preserving mixer and restore request order.

        The mixer accepts a [batch, time, channels] tensor and a LayerCache.
        A paused row retains its entire prefix, including the convolution
        halo. The first all-masked chunk instead gets an explicit zero state.
        Gathering and scattering are differentiable in both inputs and cache.
        """
        if (inputs.ndim != 3 or inputs.shape[:2] != (self.batch, self.width)
                or inputs.device != self.tokens.device):
            raise ValueError("Recurrent plan does not match the input layout")
        if offset and not previous:
            raise ValueError("A recurrent suffix needs a previous state")
        if any(t.device != inputs.device or len(t) != self.batch for t in previous.values()):
            raise ValueError("Recurrent state rows must match the input batch")
        track = use_cache or offset > 0
        if self.dense:
            snapshot = LayerCache(previous, offset) if track else None
            value = mixer(inputs, snapshot)
            return value, snapshot.current if use_cache else {}

        packed = inputs.flatten(0, 1).index_select(0, self.tokens)
        outputs, snapshots = [], []
        start = 0
        for group in self.groups:
            rows = group.rows
            old = {key: tensor.index_select(0, rows) for key, tensor in previous.items()}
            if not group.length:
                if use_cache:
                    snapshots.append(old if offset else empty_state(inputs, len(rows)))
                continue
            stop = start + len(rows) * group.length
            segment = packed[start:stop].view(len(rows), group.length, inputs.size(-1))
            snapshot = LayerCache(old, offset) if track else None
            value = mixer(segment, snapshot)
            outputs.append(value.flatten(0, 1))
            if use_cache:
                snapshots.append(snapshot.current)
            start = stop

        if outputs:
            values = torch.cat(outputs, 0)
            result = values.new_zeros(self.batch * self.width, inputs.size(-1))
            result.index_copy_(0, self.tokens, values)
            result = result.view_as(inputs)
        else:
            # Preserve a zero gradient to inputs even if the whole batch pauses.
            result = inputs.masked_fill(torch.ones_like(inputs, dtype=torch.bool), 0)
        cache = {}
        if use_cache:
            for key in snapshots[0]:
                merged = torch.cat([state[key] for state in snapshots])
                cache[key] = merged.index_select(0, self.restore)
        return result, cache
