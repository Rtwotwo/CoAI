"""Causal grouped attention over contiguous, CSR-selected or paged keys."""
# GQA reference: https://arxiv.org/abs/2305.13245
# Paged KV reference: https://arxiv.org/abs/2309.06180

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..cuda.runtime import launch


@dataclass(frozen=True)
class BlockLayout:
    """Immutable causal block rows shared by all query heads.

    Rows contain sorted logical key block indices. Empty rows have zero
    output. Tokens within the diagonal block still observe token causality.
    Layouts must describe the complete key sequence including cached tokens.
    """

    tile: int
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if type(self.tile) is not int or not 0 < self.tile < 2**30 or not self.rows:
            raise ValueError("Invalid block size or empty layout")
        for index, row in enumerate(self.rows):
            if any(type(c) is not int or not 0 <= c <= index for c in row) or tuple(sorted(set(row))) != row:
                raise ValueError("Use sorted, distinct, causal key block IDs")

    @classmethod
    def local_global(cls, length: int, tile: int, *, local: int, global_blocks=1, stride=0):
        """Combine adjacent blocks with persistent sink blocks and periodic anchors."""
        if (any(type(x) is not int for x in (length, tile, local, global_blocks, stride))
                or min(length, tile, local) < 1 or min(global_blocks, stride) < 0):
            raise ValueError("Invalid local/global block geometry")
        rows = []
        for i in range((length + tile - 1) // tile):
            visible = set(range(max(0, i - local + 1), i + 1))
            visible.update(range(min(i + 1, global_blocks)))
            if stride:
                visible.update(range(0, i + 1, stride))
            rows.append(tuple(sorted(visible)))
        return cls(tile, tuple(rows))

    def csr(self, device):
        """Pack selection metadata without allocating a token-by-token mask."""
        columns, offsets = [], [0]
        for row in self.rows:
            columns.extend(row)
            offsets.append(len(columns))
        return (torch.tensor(offsets, device=device, dtype=torch.int32),
                torch.tensor(columns or [0], device=device, dtype=torch.int32))

    def dense(self, length, device):
        """Expand block membership only for the numerical oracle."""
        blocks = torch.zeros(len(self.rows), len(self.rows), dtype=torch.bool, device=device)
        for index, row in enumerate(self.rows):
            if row:
                blocks[index, list(row)] = True
        ids = torch.arange(length, device=device) // self.tile
        return blocks[ids[:, None], ids[None]]


def decode_splits(rows: int, keys: int, width: int, *, window: int | None = None) -> int:
    """Choose a deterministic KV partition count for short-query CUDA inference.

    A single warp per query head underfills the device at low batch size.
    Keep at least 128 keys of potential work per warp, target up to 512
    warps, and leave prefills and short windows on the one-pass path.
    Explicit split counts make both paths independently benchmarkable.
    """
    if any(type(v) is not int or v < 1 for v in (rows, keys, width)):
        raise ValueError("Expected positive row, key and width counts")
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("Window must be positive")
    span = min(keys, window or keys)
    if rows >= 256 or span < 512:
        return 1
    return max(1, min(64, (512 + rows - 1) // rows, span // 128, (1 << 20) // (4 * rows * (width + 2))))


def grouped_causal_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    key_mask: Tensor | None = None,
    layout: BlockLayout | None = None,
    window: int | None = None,
    scale: float | None = None,
    softcap: float | None = None,
    backend: str = "torch",
    splits: int | None = None,
    key_starts: Tensor | None = None,
    mean_empty: bool = False,
) -> Tensor:
    """Attend with [B,Hq,Q,D] queries and [B,Hkv,K,D] keys or values.

    Query positions are right-aligned to the key sequence. The torch
    reference supports training. The CUDA kernel is inference-only and
    evaluates a running maximum, denominator and vector numerator per row.

    key_starts optionally supplies an inclusive absolute lower bound per
    query, int32 [batch, suffix]. Bounds intersect the causal, window,
    sparse and key validity masks. mean_empty selects the eager uniform
    average for empty rows instead of zero. splits controls the CUDA KV
    partition count. None uses decode_splits, one forces a single pass.
    """
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected rank-four attention tensors")
    return _attend(query, key, value, key.size(2), None, key_mask, layout, window, scale, softcap,
                   backend, splits, key_starts, mean_empty)


def paged_causal_attention(
    query: Tensor, storage: Tensor, pages: Tensor, length: int, *,
    window: int | None = None, backend="torch", splits: int | None = None,
) -> Tensor:
    """Read a physical [pages,2,Hkv,page_size,D] cache without concatenating keys.

    The page table has shape [B,ceil(length/page_size)]. Rows may share
    physical pages. The last page can be partially filled. Only the torch
    oracle materializes a contiguous logical sequence. CUDA splits partition
    logical token offsets before resolving their physical page addresses.
    """
    if (query.ndim != 4 or storage.ndim != 5 or storage.size(1) != 2 or not storage.numel()
            or type(length) is not int or length < 1):
        raise ValueError("Invalid physical cache")
    size = storage.size(3)
    if (pages.shape != (query.size(0), (length + size - 1) // size)
            or pages.dtype not in (torch.int32, torch.long) or pages.device != storage.device
            or ((pages < 0) | (pages >= storage.size(0))).any()):
        raise ValueError("Invalid physical page table")
    return _attend(query, storage, storage, length, pages.int().contiguous(), None, None,
                   window, None, None, backend, splits, None, False)


def _attend(q, k, v, length, pages, mask, layout, window, scale, cap, backend, splits, key_starts, mean_empty):
    b, heads, steps, width = q.shape
    groups = k.size(1 if pages is None else 2)
    if (not q.numel() or not groups or heads % groups or steps > length or not q.is_floating_point()
            or (pages is None and b != k.size(0)) or k.size(-1) != width
            or any(t.device != q.device or t.dtype != q.dtype for t in (k, v))):
        raise ValueError("Incompatible grouped attention tensors")
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("Window must be positive")
    scale = width ** -0.5 if scale is None else scale
    if not 0 < scale < math.inf or (cap is not None and not 0 < cap < math.inf):
        raise ValueError("Invalid attention scale or cap")
    if mask is not None and (mask.shape != (b, length) or mask.dtype != torch.bool or mask.device != q.device):
        raise ValueError("Expected a boolean key mask on the query device")
    if layout is not None and len(layout.rows) != (length + layout.tile - 1) // layout.tile:
        raise ValueError("Block layout does not cover the key sequence")
    if key_starts is not None and (key_starts.shape != (b, steps) or key_starts.dtype != torch.int32
                                   or key_starts.device != q.device):
        raise ValueError("Expected int32 key_starts [batch, suffix] on the query device")
    if type(mean_empty) is not bool:
        raise ValueError("mean_empty must be a boolean")
    if splits is not None and (type(splits) is not int or not 1 <= splits <= 128 or backend != "cuda"):
        raise ValueError("Explicit splits require the CUDA backend and an integer in [1, 128]")
    if backend == "cuda":
        if width > 256 or not q.is_cuda:
            raise RuntimeError("CUDA attention requires head width at most 256 on a CUDA device")
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            raise RuntimeError("Use torch for training or disable gradients for CUDA attention")
        if length * width * b * groups >= 2**31:
            raise ValueError("Logical key cache exceeds the supported index range")
        offsets, columns = (None, None) if layout is None else layout.csr(q.device)
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        rows = b * heads * steps
        if splits is None:
            splits = decode_splits(rows, length, width, window=window)
        partial = None
        if splits > 1:
            if rows * splits * (width + 2) > 2**24:
                raise ValueError("Split attention workspace exceeds 64 MiB")
            partial = torch.empty((rows, splits, width + 2), device=q.device, dtype=torch.float32)
        keys = k.contiguous()
        values = keys if v is k else v.contiguous()
        launch("online_gqa", q, (rows * splits + 3) // 4, 128,
               q.contiguous(), keys, values, out,
               None if mask is None else mask.contiguous(), pages, offsets, columns,
               b, heads, groups, steps, length, width, window or 0,
               k.size(3) if pages is not None else 0, 1 if layout is None else layout.tile,
               float(scale), float(cap or 0.), None if key_starts is None else key_starts.contiguous(),
               int(mean_empty), partial, splits)
        if splits > 1:
            launch("merge_gqa_splits", q, (rows + 3) // 4, 128, partial, out, values,
                   rows, heads, groups, steps, length, width, splits, int(mean_empty))
        return out
    if backend != "torch":
        raise ValueError("Use torch or cuda")
    if pages is not None:
        logical = k[pages.long()].permute(0, 2, 3, 1, 4, 5).flatten(3, 4)
        k, v = logical[:, :, :, :length].unbind(1)
    work = torch.float64 if q.dtype == torch.float64 else torch.float32
    k, v = (t.to(work).repeat_interleave(heads // groups, 1) for t in (k, v))
    scores = (q.to(work) @ k.transpose(-2, -1)) * scale
    if cap is not None:
        scores = (scores / cap).tanh() * cap
    columns = torch.arange(length, device=q.device)
    distance = columns[-steps:, None] - columns[None, :]
    visible = distance >= 0
    if window:
        visible &= distance < window
    if layout is not None:
        visible &= layout.dense(length, q.device)[-steps:]
    if key_starts is not None:
        visible = visible & (columns >= key_starts[:, None, :, None])
    if mask is not None:
        visible = visible & mask[:, None, None, :]
    weights = scores.masked_fill(~visible, torch.finfo(work).min).softmax(-1)
    if not mean_empty:
        weights = weights.masked_fill(~visible, 0.)
    return (weights @ v).to(q.dtype)
