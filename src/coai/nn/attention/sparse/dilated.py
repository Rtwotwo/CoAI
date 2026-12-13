"""Dilated causal windows with per-head spacings and grouped KV storage."""
# Dilated windows in Longformer, https://arxiv.org/abs/2004.05150

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...functional import Backend, attend


class DilatedAttention(nn.Module):
    """Read a fixed number of relative lags from each query head.

    Head h reads offsets 0, d[h], ..., (window - 1) * d[h]. The dilation
    schedule cycles when it is shorter than the number of heads. Unlike a
    global landmark mask, every window moves with its query. A head with
    dilation one provides a local path between neighboring tokens.

    Inputs have layout [batch, heads, time, width]. The key and value head
    count may be any divisor of the query head count. Work is tiled along
    the time axis to bound the size of the gathered key and value tensors.
    """

    def __init__(
        self,
        window: int,
        rates: Sequence[int] = (1, 2, 4, 8),
        *,
        block_size: int = 64,
        backend: Backend = "sdpa",
    ):
        super().__init__()
        if min(window, block_size) < 1 or not rates:
            raise ValueError("Provide a positive window, tile size and at least one rate")
        if any(type(rate) is not int or rate < 1 for rate in rates):
            raise ValueError("Dilation rates must be positive integers")
        if backend not in ("sdpa", "eager", "online"):
            raise ValueError("Dilated attention requires an explicit-mask backend")
        self.window = window
        self.rates = tuple(rates)
        self.block_size = block_size
        self.backend = backend

    def history_size(self, heads: int) -> int:
        """Return the number of consecutive KV rows sufficient for any next query."""
        if heads < 1:
            raise ValueError("Expected at least one query head")
        return (self.window - 1) * max(self.rates[:heads])

    def _append(
        self, key: Tensor, value: Tensor, heads: int, cache: LayerCache
    ) -> tuple[Tensor, Tensor]:
        """Recover only the retained suffix and snapshot a storage-independent tail."""
        history = self.history_size(heads)
        prefix = min(history, cache.offset)

        def append(name: str, new: Tensor) -> Tensor:
            if prefix:
                previous = cache.previous.get(name)
                expected = (*new.shape[:2], prefix, new.size(-1))
                if previous is None or previous.shape != expected or previous.dtype != new.dtype:
                    raise ValueError(f"Incompatible dilated cache for {name}")
                new = torch.cat((previous, new), dim=2)
            # A view would keep an arbitrarily long prefill allocation alive.
            if history:
                cache.current[name] = new[:, :, -history:].clone()
            return new

        return append("key", key), append("value", value)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, *,
        cache: LayerCache | None = None, groups: int = 1,
    ) -> Tensor:
        """Gather projected rows directly, without creating a time-by-time mask."""
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or not query.numel():
            raise ValueError("Expected nonempty rank-four projected tensors")
        batch, heads, length, width = query.shape
        if groups < 1 or heads != key.size(1) * groups or key.shape[:3] != value.shape[:3]:
            raise ValueError("Invalid grouped key and value geometry")
        if key.shape[0] != batch or key.shape[2:] != (length, width):
            raise ValueError("All projections must describe the same new suffix")
        if cache is not None:
            key, value = self._append(key, value, heads, cache)
        prefix = key.size(2) - length
        indices = torch.arange(heads, device=query.device)
        rates = torch.tensor(self.rates, device=query.device)[indices % len(self.rates)]
        source_heads = (indices // groups)[:, None, None]
        # No query in this append can use more than this many rows.
        taps = torch.arange(min(self.window, key.size(2)), device=query.device)
        lags = rates[:, None, None] * taps
        outputs = []
        for start in range(0, length, self.block_size):
            stop = min(length, start + self.block_size)
            rows = torch.arange(prefix + start, prefix + stop, device=query.device)
            positions = rows[None, :, None] - lags
            allowed = positions >= 0
            positions = positions.clamp_min(0)
            # Advanced indexing matches query heads to KV heads before the
            # gather. Each query becomes a one-row attention problem.
            selected_k = key[:, source_heads, positions, :]
            selected_v = value[:, source_heads, positions, :]
            mixed = attend(
                query[:, :, start:stop, None, :], selected_k, selected_v,
                mask=allowed[None, :, :, None, :], backend=self.backend,
            )
            outputs.append(mixed.squeeze(-2))
        return torch.cat(outputs, dim=2)
