"""Read single-token GQA from paged KV histories with optional shared prefixes.

The page table is built from host-owned leases once per group. It is reused
by every layer. CUDA performs a split reduction over visible history and
writes K/V directly into the last page. PyTorch provides a per-row reference.

References
https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.flashinfer.ai/api/attention.html
"""

import math

import torch
from torch import Tensor

from ..cuda.runtime import launch


class PagedStep:
    """A checked table for one append, shared across a decoder stack.

    Storage order is [2 * layers, pages * page_size, kv_heads, head_dim].
    Each row lists exactly the pages covering history and one new token.
    By default all pages are private. Each readonly_pages count marks that
    many complete pages at the start of a row as immutable. Only those pages
    may be shared across rows. The append page is always private, even at a
    page boundary. The caller owns the stream, the logical cursors and the
    lifetime of the pages until commit.
    """

    def __init__(self, storage: Tensor, page_size: int, lengths, pages, *, backend="torch",
                 readonly_pages=None):
        if backend not in ("torch", "cuda"):
            raise ValueError("Choose torch or cuda for paged attention")
        if (storage.ndim != 4 or not storage.numel() or storage.size(0) % 2
                or not storage.is_contiguous() or storage.is_neg() or storage.requires_grad
                or storage.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or storage.device.type not in ("cpu", "cuda")):
            raise ValueError("Expected contiguous inference KV planes")
        if type(page_size) is not int or page_size < 1 or storage.size(1) % page_size:
            raise ValueError("Expected a positive page size dividing the KV arena")
        if backend == "cuda":
            if not storage.is_cuda or torch.version.hip:
                raise ValueError("Paged CUDA decoding requires an NVIDIA device")
            if storage.size(-1) > 256 or storage[0].numel() >= 2**31:
                raise ValueError("CUDA requires at most 256 channels and 32-bit plane offsets")
        self._kv = storage
        self._backend = backend
        self._size = page_size
        self._count = storage.size(1) // page_size
        self._lengths = tuple(lengths)
        self._pages = tuple(tuple(row) for row in pages)
        if not self._lengths or len(self._lengths) != len(self._pages):
            raise ValueError("Each request needs a history length and a page row")
        try:
            counts = (0,) * len(self._lengths) if readonly_pages is None else tuple(readonly_pages)
        except TypeError as exc:
            raise ValueError("Expected one readonly_pages count per request") from exc
        if len(counts) != len(self._lengths):
            raise ValueError("Expected one readonly_pages count per request")

        readonly = set()
        writable = set()
        page_limit = min(self._count, 2**31)  # Physical IDs occupy signed int32 table entries.
        for n, row, count in zip(self._lengths, self._pages, counts, strict=True):
            if type(n) is not int or not 0 <= n < 2**30 or len(row) != n // page_size + 1:
                raise ValueError("Page row must cover the history and the new column")
            if type(count) is not int or not 0 <= count <= n // page_size:
                raise ValueError("readonly_pages must count complete history pages")
            if any(type(page) is not int or not 0 <= page < page_limit for page in row):
                raise ValueError("Invalid physical page")
            if len(set(row)) != len(row):
                raise ValueError("A request cannot use the same physical page twice")
            # Check both directions so a writer cannot precede or follow a reader.
            prefix, suffix = row[:count], row[count:]
            if not writable.isdisjoint(row) or not readonly.isdisjoint(suffix):
                raise ValueError("Writable pages must be disjoint across requests")
            readonly.update(prefix)
            writable.update(suffix)
        columns = max(map(len, self._pages))
        if len(self._lengths) * (columns + 1) >= 2**31:
            raise ValueError("Page table too large")
        data = [(n, *row, *([-1] * (columns - len(row))))
                for n, row in zip(self._lengths, self._pages, strict=True)]
        self._table = torch.tensor(data, device=storage.device, dtype=torch.int32)
        self._stream = torch.cuda.current_stream(storage.device) if storage.is_cuda else None

    @property
    def table_bytes(self):
        return self._table.numel() * self._table.element_size()

    def positions(self):
        """Past lengths for physical chunk boundaries and NoPE temperature."""
        return self._table[:, :1].long()

    @torch.inference_mode()
    def attend(self, layer, query, key, value, *, scale, window=None, chunk=None):
        """Return [batch, heads, 1, width] and stage one new column in this layer.

        The projected Q/K already carry the model's positional encoding.
        Window and fixed-chunk limits count the current token inclusively.
        Unused pages and stale tails are never visible to the attention.
        """
        if self._stream is not None and torch.cuda.current_stream(self._kv.device) != self._stream:
            raise RuntimeError("Use the stream that owns the page table")
        if type(layer) is not int or not 0 <= layer < self._kv.size(0) // 2:
            raise ValueError("Layer index outside the KV arena")
        if any(v is not None and (type(v) is not int or not 0 < v < 2**30) for v in (window, chunk)):
            raise ValueError("Attention limits must be positive integers")
        if not math.isfinite(scale) or not 0 < scale <= torch.finfo(torch.float32).max:
            raise ValueError("Invalid attention scale")
        batch = len(self._lengths)
        kv_heads, width = self._kv.shape[-2:]
        if (query.ndim != 4 or query.size(0) != batch or not query.size(1) or query.size(1) % kv_heads
                or query.shape[-2:] != (1, width) or key.shape != (batch, kv_heads, 1, width)
                or value.shape != key.shape):
            raise ValueError("Expected compatible single-token GQA projections")
        for x in (query, key, value):
            if (x.device != self._kv.device or x.dtype != self._kv.dtype or x.requires_grad
                    or x.layout != torch.strided or x.is_neg()
                    or x.untyped_storage().data_ptr() == self._kv.untyped_storage().data_ptr()):
                raise ValueError("Expected independent inference projections matching the KV arena")
        keys, values = self._kv[2 * layer:2 * layer + 2].unbind(0)
        if self._backend == "cuda":
            return self._cuda(query, key, value, keys, values, scale, window, chunk)
        return self._reference(query, key, value, keys, values, scale, window, chunk)

    def _reference(self, query, key, value, keys, values, scale, window, chunk):
        outputs = []
        groups = query.size(1) // key.size(1)
        for i, (n, pages) in enumerate(zip(self._lengths, self._pages, strict=True)):
            first = max(0, n + 1 - window if window else 0, n - n % chunk if chunk else 0)
            dest = pages[-1] * self._size + n % self._size
            keys[dest].copy_(key[i, :, 0])
            values[dest].copy_(value[i, :, 0])
            # Only the slow reference gathers a contiguous per-row history.
            pos = torch.arange(first, n + 1, device=query.device)
            physical = self._table[i, 1:][pos // self._size].long() * self._size + pos % self._size
            k = keys.index_select(0, physical).transpose(0, 1).float()
            v = values.index_select(0, physical).transpose(0, 1).float()
            q = query[i].reshape(key.size(1), groups, query.size(-1)).float()
            weights = (q @ k.transpose(-1, -2) * scale).softmax(-1)
            outputs.append((weights @ v).reshape_as(query[i]).to(query.dtype))
        return torch.stack(outputs)

    def _cuda(self, query, key, value, keys, values, scale, window, chunk):
        batch, heads, _, width = query.shape
        rows = batch * heads
        if rows * (width + 2) >= 2**31:
            raise ValueError("Too many CUDA output elements")
        span = max(self._lengths) + 1
        span = min(span, window or span, chunk or span)
        splits = max(1, min(128, (span + 63) // 64, (2 << 20) // (rows * (width + 2))))
        scratch = torch.empty((rows, splits, width + 2), device=query.device, dtype=torch.float32)
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        launch("slot_partial", value, (rows * splits + 3) // 4, 128,
               query.contiguous(), key.contiguous(), value.contiguous(), keys, values, self._table,
               scratch, rows, heads, key.size(1), width, self._size, self._count,
               self._table.size(1), splits, float(scale), window or 0, chunk or 0)
        launch("branch_merge", value, (rows + 3) // 4, 128, scratch, output, rows, splits, width)
        return output
