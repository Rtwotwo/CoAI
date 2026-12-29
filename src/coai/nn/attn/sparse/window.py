"""Exact local, prefix and landmark masks with compact KV retention."""
# Sliding-window attention reference: https://arxiv.org/abs/2310.06825

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...functional import Backend, attend


class SparseAttention(nn.Module):
    """Evaluate causal windows with optional global prefix and landmark keys.

    A query sees the last `window` tokens including itself, the first `sinks`
    tokens, and positions divisible by `stride` if enabled. Block size bounds
    temporary storage without changing visibility. A fixed landmark stride
    still gives quadratic work at long lengths.
    """

    def __init__(self, window: int, block_size: int = 64, sinks: int = 0, stride: int = 0,
                 sink_heads: int | None = None, backend: Backend = "sdpa"):
        super().__init__()
        if min(window, block_size) < 1 or min(sinks, stride) < 0:
            raise ValueError("Invalid sparse attention geometry")
        self.window, self.block_size = window, block_size
        self.sinks, self.stride = sinks, stride
        self.sink = nn.Parameter(torch.zeros(sink_heads)) if sink_heads else None
        self.backend = backend

    def _positions(self, start: int, stop: int, device: torch.device) -> Tensor:
        """Return sorted absolute candidates for [start, stop), without duplicates.

        When start == stop the result is exactly the history required before
        the next query. The query itself consumes one slot in its window.
        """
        left = max(0, start - self.window + 1)
        parts = [torch.arange(min(left, self.sinks), device=device)]
        if self.stride:
            first = -(-self.sinks // self.stride) * self.stride
            if first < left:
                parts.append(torch.arange(first, left, self.stride, device=device))
        parts.append(torch.arange(left, stop, device=device))
        return torch.cat(parts)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, *,
        cache: LayerCache | None = None, groups: int = 1,
    ) -> Tensor:
        """Attend to a prefix or append a suffix to a compact, unexpanded GQA cache.

        Absolute coordinates determine visibility and landmark membership.
        Search only the retained coordinates to map them back to storage rows.
        No old snapshot is modified, even if decoding branches from a prefix.
        """
        length = query.size(-2)
        offset = key.size(-2) - length if cache is None else cache.offset
        if offset < 0 or not length or key.shape[:-1] != value.shape[:-1]:
            raise ValueError("Queries must be a nonempty suffix")
        end = offset + length
        stored = None
        if cache is not None:
            if key.size(-2) != length:
                raise ValueError("Only newly projected keys belong in a cached append")
            if offset:
                previous = cache.previous
                if key.dtype != previous["key"].dtype or value.dtype != previous["value"].dtype:
                    raise ValueError("Sparse cache precision changed between appends")
                key = torch.cat((previous["key"], key), dim=-2)
                value = torch.cat((previous["value"], value), dim=-2)
                stored = self._positions(offset, end, query.device)
                if stored.numel() != key.size(-2):
                    raise ValueError("Sparse history does not match the expected layout")
            keep = self._positions(end, end, query.device)
            rows = keep if stored is None else torch.searchsorted(stored, keep)
            cache.current["key"] = key.index_select(-2, rows)
            cache.current["value"] = value.index_select(-2, rows)
        outputs = []
        for start in range(offset, end, self.block_size):
            stop = min(start + self.block_size, end)
            indices = self._positions(start, stop, query.device)
            distance = torch.arange(start, stop, device=query.device)[:, None] - indices
            visible = (distance < self.window) | (indices < self.sinks)
            if self.stride:
                visible |= indices.remainder(self.stride) == 0
            queries = query[..., start - offset:stop - offset, :]
            rows = indices if stored is None else torch.searchsorted(stored, indices)
            keys, values = key.index_select(-2, rows), value.index_select(-2, rows)
            if groups > 1:
                keys = keys.repeat_interleave(groups, dim=1)
                values = values.repeat_interleave(groups, dim=1)
            mask = visible & (distance >= 0)
            if self.sink is None:
                outputs.append(attend(queries, keys, values, mask=mask, backend=self.backend))
            else:
                # A virtual zero value absorbs probability, unlike prefix tokens.
                scores = queries @ keys.transpose(-2, -1) * queries.size(-1) ** -0.5
                scores = scores.float().masked_fill(~mask, -torch.inf)
                bias = self.sink.float()[None, :, None, None].expand(*scores.shape[:-1], 1)
                weights = torch.cat((scores, bias), -1).softmax(-1)[..., :-1]
                outputs.append(weights.to(values.dtype) @ values)
        return torch.cat(outputs, dim=-2)
