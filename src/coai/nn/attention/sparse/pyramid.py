"""Streaming causal attention over an exact tail and dyadic prefix summaries."""
# Local dyadic design. Related multiscale attention at https://arxiv.org/abs/2107.11906

import math

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...functional import Backend, attend


class PyramidAttention(nn.Module):
    """Compress expired keys and values using a binary carry operation.

    At position t the most recent W keys, including t, remain exact. Older
    positions form a disjoint cover of power-of-two intervals. Store one
    mean key and one mean value for each occupied level. A block of size n
    receives log(n) additional score mass. When queries score all members
    of each block equally this yields the exact dense output. In general
    both the key aggregation and the value aggregation are approximations.

    Project and rotate each key before compression. The bank retains at
    most W-1 raw rows plus floor(log2(t+1))+1 summary rows per KV head.
    This sequential implementation favors inspectable state transitions
    and arbitrary append boundaries over parallel training throughput.
    """

    def __init__(self, window: int, *, backend: Backend = "sdpa"):
        super().__init__()
        if window < 1:
            raise ValueError("The exact window must include the current token")
        if backend not in ("sdpa", "eager", "online"):
            raise ValueError("Pyramid attention needs additive score biases")
        self.window, self.backend = window, backend

    @staticmethod
    def _carry(bank: dict[int, Tensor], row: Tensor) -> None:
        """Merge adjacent intervals of equal size until a free level is found.

        The dictionary is local to the current call. Never mutate a stored
        tensor because it can also belong to a shared prefix snapshot.
        """
        level = 0
        while level in bank:
            row = bank.pop(level) * 0.5 + row * 0.5
            level += 1
        bank[level] = row

    def _restore(
        self, suffix: Tensor, cache: LayerCache | None,
    ) -> tuple[dict[int, Tensor], Tensor]:
        """Infer the occupied levels from the binary digits of the expired count."""
        bank: dict[int, Tensor] = {}
        if cache is None or not cache.offset:
            return bank, suffix
        tail_size = min(cache.offset, self.window - 1)
        expired = cache.offset - tail_size

        def require(name: str, count: int) -> Tensor:
            previous = cache.previous.get(name)
            expected = (*suffix.shape[:2], count, suffix.shape[-1])
            if previous is None or previous.shape != expected or previous.dtype != suffix.dtype:
                raise ValueError(f"Invalid pyramid cache entry {name}")
            return previous

        for level in range(expired.bit_length()):
            if (expired >> level) & 1:
                bank[level] = require(f"level_{level}", 1)
        if tail_size:
            suffix = torch.cat((require("tail", tail_size), suffix), dim=2)
        return bank, suffix

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, *,
        cache: LayerCache | None = None, groups: int = 1,
    ) -> Tensor:
        """Consume equally long projected suffixes in [batch, heads, time, width]."""
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or not query.numel():
            raise ValueError("Expected nonempty projections with four axes")
        if groups < 1 or key.size(1) * groups != query.size(1) or key.shape[:3] != value.shape[:3]:
            raise ValueError("Invalid grouped KV shape")
        if key.size(0) != query.size(0) or key.shape[2:] != query.shape[2:]:
            raise ValueError("Query and key suffixes must align")
        width = query.size(-1)
        # Fusing key/value storage guarantees identical interval boundaries.
        # Accumulate means in FP32 even for long half-precision rollouts.
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        bank, rows = self._restore(torch.cat((key, value), dim=-1).to(dtype), cache)
        prefix = rows.size(2) - query.size(2)
        outputs = []
        for index in range(query.size(2)):
            stop = prefix + index + 1
            start = max(0, stop - self.window)
            recent = rows[:, :, start:stop]
            levels = sorted(bank, reverse=True)
            if levels:
                candidates = torch.cat([bank[level] for level in levels] + [recent], dim=2)
                # A single representative replaces 2**level identical scores.
                bias = query.new_tensor([level * math.log(2) for level in levels] + [0.] * recent.size(2))
            else:
                candidates, bias = recent, None
            if groups > 1:
                candidates = candidates.repeat_interleave(groups, dim=1)
            keys = candidates[..., :width].to(query.dtype)
            values = candidates[..., width:].to(query.dtype)
            mixed = attend(
                query[:, :, index:index + 1], keys, values,
                mask=None if bias is None else bias[None, :], backend=self.backend,
            )
            outputs.append(mixed)
            # The oldest exact token becomes a summary for the NEXT query.
            if recent.size(2) == self.window:
                self._carry(bank, recent[:, :, :1])
        if cache is not None:
            if self.window > 1:
                cache.current["tail"] = rows[:, :, -(self.window - 1):].clone()
            for level, summary in bank.items():
                cache.current[f"level_{level}"] = summary.clone()
        return torch.cat(outputs, dim=2).to(value.dtype)
