"""Causal attention kernels, learned projections and depth recurrence."""

from typing import Literal

import torch
from torch import Tensor, nn

from .cache import LayerCache
from .connections import HyperConnection
from .functional import Backend, attend
from .layers import RotaryEmbedding, YaRN
from .paged import PagedLayerCache
from .position import ALiBi

Pattern = Literal["dense", "window", "strided", "sink", "alibi", "nope"]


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


class SelfAttention(nn.Module):
    """Causal MHA, GQA or MQA with interchangeable visibility patterns.

    Set kv_heads to heads for MHA, one for MQA, or a divisor for GQA.
    Projection weights are independent of the visibility pattern.
    """

    def __init__(self, dim: int, heads: int, kv_heads: int | None = None, *,
                 pattern: Pattern = "dense", window: int = 128, block_size: int = 64,
                 sinks: int = 0, stride: int = 16, rope_base: float = 10000.0,
                 rope_scale: float = 1.0, rotary_dim: int | None = None,
                 yarn: YaRN | None = None, backend: Backend = "sdpa", qk_norm: bool = False,
                 output_gate: bool = False):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if min(dim, heads, kv_heads) <= 0 or dim % heads or heads % kv_heads:
            raise ValueError("Expected dim divisible by heads and heads divisible by kv_heads")
        if pattern not in ("dense", "window", "strided", "sink", "alibi", "nope"):
            raise ValueError(f"Unknown attention pattern: {pattern}")
        if pattern == "strided" and stride < 1:
            raise ValueError("Invalid attention pattern or landmark stride")
        self.width, self.groups = dim // heads, heads // kv_heads
        if rotary_dim is not None and rotary_dim > self.width:
            raise ValueError("rotary_dim exceeds the head width")
        self.rope = None
        if pattern not in ("alibi", "nope"):
            self.rope = RotaryEmbedding(self.width if rotary_dim is None else rotary_dim,
                                         rope_base, rope_scale, yarn)
        self.bias = ALiBi(heads) if pattern == "alibi" else None
        self.backend = backend
        self.qk_norm = qk_norm
        if backend == "flash" and pattern not in ("dense", "nope"):
            raise ValueError("Explicit Flash SDPA is reserved for dense attention")
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.value = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False) if output_gate else None
        self.sparse = None if pattern in ("dense", "alibi", "nope") else SparseAttention(
            window, block_size, sinks, stride if pattern == "strided" else 0,
            sink_heads=heads if pattern == "sink" else None, backend=backend,
        )

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Map [batch, time, dim] to an attention update of the same shape."""
        def split_heads(projected: Tensor) -> Tensor:
            return projected.unflatten(-1, (-1, self.width)).transpose(1, 2)

        offset = cache.offset if cache is not None else 0
        query = split_heads(self.query(inputs))
        key = split_heads(self.key(inputs))
        if self.qk_norm:
            query = query * torch.rsqrt(query.float().square().mean(-1, True) + 1e-6).to(query.dtype)
            key = key * torch.rsqrt(key.float().square().mean(-1, True) + 1e-6).to(key.dtype)
        if self.rope is not None:
            query, key = self.rope(query, offset), self.rope(key, offset)
        value = split_heads(self.value(inputs))
        if isinstance(cache, PagedLayerCache):
            if self.sparse is not None or self.bias is not None:
                raise ValueError("Paged attention expects dense rotary or NoPE projections")
            context = cache.attend(query, key, value, self.groups)
        elif self.sparse is not None:
            context = self.sparse(query, key, value, cache=cache, groups=self.groups)
        else:
            if cache is not None:
                key = cache.append("key", key, axis=2)
                value = cache.append("value", value, axis=2)
            if self.groups > 1:
                key = key.repeat_interleave(self.groups, dim=1)
                value = value.repeat_interleave(self.groups, dim=1)
            mask = None
            if self.bias is not None:
                mask = self.bias(query.size(-2), key.size(-2), dtype=query.dtype)
            context = attend(query, key, value, causal=mask is None, mask=mask, backend=self.backend)
        mixed = context.transpose(1, 2).flatten(2)
        if self.gate is not None:
            mixed = mixed * self.gate(inputs).sigmoid()
        return self.output(mixed)


class LoopAttention(nn.Module):
    """Reapply one pre-normalized attention branch with tied parameters.

    Each step recomputes Q/K/V from the previous residual state. The result
    already includes the residual. This is recurrence over depth, not time.
    """

    def __init__(self, attention: nn.Module, norm: nn.Module, steps: int = 1,
                 connection: HyperConnection | None = None):
        super().__init__()
        if steps < 1:
            raise ValueError("steps must be positive")
        self.attention, self.norm, self.steps = attention, norm, steps
        self.connection = connection

    def forward(self, states: Tensor, caches: list[LayerCache] | None = None, **kwargs) -> Tensor:
        """Refine all token states without detaching intermediate gradients."""
        for step in range(self.steps):
            if caches is not None:
                kwargs["cache"] = caches[step]
            if self.connection is None:
                states = states + self.attention(self.norm(states), **kwargs)
            else:
                merged, bypass, write = self.connection(states)
                update = self.attention(self.norm(merged), **kwargs)
                states = bypass + write * update.unsqueeze(-2)
        return states
