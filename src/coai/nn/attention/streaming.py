"""Trainable grouped projections with block sparsity and bounded streaming history."""
# StreamingLLM reference: https://arxiv.org/abs/2309.17453

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ...kernels import BlockLayout, grouped_causal_attention
from ..position import RotaryEmbedding


class _GroupedProjection(nn.Module):
    """Project directly into query and grouped KV head layouts before rotation."""

    def __init__(self, dim: int, heads: int, kv_heads: int):
        super().__init__()
        if (any(type(x) is not int or x < 1 for x in (dim, heads, kv_heads))
                or dim % (2 * heads) or heads % kv_heads):
            raise ValueError("Expected complete even-width query and key/value heads")
        self.heads, self.kv_heads = heads, kv_heads
        self.width = dim // heads
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.value = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.rotary = RotaryEmbedding(self.width)

    def project(self, hidden, offset=0):
        if hidden.ndim != 3 or not hidden.numel() or hidden.size(-1) != self.query.in_features:
            raise ValueError("Expected nonempty [batch, time, hidden] features")
        q = self.query(hidden).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        k = self.key(hidden).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        v = self.value(hidden).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        return self.rotary(q, offset), self.rotary(k, offset), v

    def combine(self, context):
        return self.out(context.transpose(1, 2).flatten(2))


class BlockSparseAttention(_GroupedProjection):
    """Apply a static block pattern without materializing a dense token mask.

    The torch training path gathers only selected K/V blocks per query
    tile. The CUDA inference path traverses CSR metadata in the kernel.
    Layout indices address absolute logical positions, including the
    diagonal block, where individual token causality is still enforced.
    """

    def __init__(self, dim, heads, kv_heads, *, tile=64, local=2, global_blocks=1, stride=0):
        super().__init__(dim, heads, kv_heads)
        self.options = dict(tile=tile, local=local, global_blocks=global_blocks, stride=stride)
        BlockLayout.local_global(1, **self.options)

    def forward(self, hidden, *, layout=None, backend="torch"):
        q, k, v = self.project(hidden)
        length = hidden.size(1)
        if layout is None:
            layout = BlockLayout.local_global(length, **self.options)
        if len(layout.rows) != (length + layout.tile - 1) // layout.tile:
            raise ValueError("Expected a block row for every query tile")
        if backend in ("cuda", "dense"):
            mode = "torch" if backend == "dense" else "cuda"
            return self.combine(grouped_causal_attention(q, k, v, layout=layout, backend=mode))
        if backend != "torch":
            raise ValueError("Expected torch, cuda or dense")
        chunks = []
        positions = torch.arange(length, device=q.device)
        for index, blocks in enumerate(layout.rows):
            start = index * layout.tile
            end = min(start + layout.tile, length)
            queries = q[:, :, start:end]
            if not blocks:
                chunks.append(queries * 0)
                continue
            ids = torch.cat([positions[b * layout.tile:(b + 1) * layout.tile] for b in blocks])
            keys = k.index_select(2, ids).repeat_interleave(self.heads // self.kv_heads, 1)
            values = v.index_select(2, ids).repeat_interleave(self.heads // self.kv_heads, 1)
            keep = positions[start:end, None] >= ids[None]
            chunks.append(nn.functional.scaled_dot_product_attention(queries, keys, values, attn_mask=keep))
        return self.combine(torch.cat(chunks, dim=2))


@dataclass(frozen=True)
class SinkCache:
    """A branch-local snapshot with absolute positions for the retained keys."""

    owner: object
    length: int
    positions: Tensor
    key: Tensor
    value: Tensor

    def select(self, rows: Tensor):
        if rows.ndim != 1 or rows.dtype != torch.long or not rows.numel():
            raise ValueError("Expected one-dimensional beam indices")
        rows = rows.to(self.key.device)
        return SinkCache(self.owner, self.length, self.positions, self.key.index_select(0, rows),
                         self.value.index_select(0, rows))


class SinkWindowAttention(_GroupedProjection):
    """Keep an initial prefix and a moving token window with absolute RoPE.

    Prefix keys are real tokens. The optional learnable softmax sink is
    separate. It adds one scalar per head to the denominator and contributes
    no value vector. The two features can be enabled independently.
    """

    def __init__(self, dim, heads, kv_heads, *, window=512, prefix=4, learnable_sink=False):
        super().__init__(dim, heads, kv_heads)
        if type(window) is not int or type(prefix) is not int or window < 1 or prefix < 0:
            raise ValueError("Invalid window or prefix capacity")
        self.window, self.prefix = window, prefix
        self.sink = nn.Parameter(torch.zeros(heads)) if learnable_sink else None
        self._owner = object()

    def _evaluate(self, hidden, cache, retain):
        start = 0 if cache is None else cache.length
        q, k, v = self.project(hidden, start)
        length = start + hidden.size(1)
        rows = torch.arange(start, length, device=hidden.device)
        columns = rows
        if cache is not None:
            if (cache.owner is not self._owner or cache.key.size(0) != hidden.size(0)
                    or cache.key.device != k.device or cache.key.dtype != k.dtype):
                raise ValueError("Incompatible sink-window snapshot")
            columns = torch.cat((cache.positions, columns))
            k = torch.cat((cache.key, k), 2)
            v = torch.cat((cache.value, v), 2)
        distance = rows[:, None] - columns
        visible = (distance >= 0) & ((columns < self.prefix) | (distance < self.window))
        count = self.heads // self.kv_heads
        work = torch.float64 if q.dtype == torch.float64 else torch.float32
        keys = k.repeat_interleave(count, 1).to(work)
        scores = (q.to(work) @ keys.transpose(-1, -2)) * self.width ** -0.5
        scores = scores.masked_fill(~visible, -torch.inf)
        if self.sink is not None:
            sink = self.sink.to(work)[None, :, None, None].expand(*scores.shape[:-1], 1)
            scores = torch.cat((scores, sink), -1)
        weights = scores.softmax(-1)[..., :columns.numel()]
        result = self.combine((weights @ v.repeat_interleave(count, 1).to(work)).to(q.dtype))
        if not retain:
            return result, None

        # Store only positions visible to the next query. Advanced indexing
        # allocates independent storage, even for a very large initial prefill.
        keep = (columns < self.prefix) | (columns > length - self.window)
        return result, SinkCache(self._owner, length, columns[keep], k[:, :, keep], v[:, :, keep])

    def forward(self, hidden):
        return self._evaluate(hidden, None, False)[0]

    @torch.no_grad()
    def decode(self, hidden, cache: SinkCache | None = None):
        """Append an arbitrary suffix. The caller may keep and branch the old snapshot."""
        return self._evaluate(hidden, cache, True)
