"""Causal GQA over a pinned, read-only prefix and an uncommitted suffix.

Both paths stream the two sources into one online softmax. There is no
append slot in the page table, even if the final prefix page is full.

References
https://docs.flashinfer.ai/tutorials/kv_layout.html#ragged-tensor
https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py
https://arxiv.org/abs/1805.02867
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from ..cuda.runtime import launch
from .paged_scatter import _allocation


_QUERY_BLOCK = 32
_KV_BLOCK = 128


def _check_eager(device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("CUDA graph capture cannot revalidate pinned prefix leases on replay")


def _first(position, window, chunk):
    """Earliest visible absolute column, inclusive and monotone in position."""
    return max(0, position + 1 - window if window else 0, position - position % chunk if chunk else 0)


def _suffix_plan(lengths, batch, channels):
    """Return host token offsets and cumulative counts of request-local pairs."""
    if (not isinstance(lengths, Sequence) or isinstance(lengths, (str, bytes, bytearray))
            or len(lengths) != batch):
        raise ValueError("Expected one suffix length per request")
    offsets, pairs = [0], [0]
    for n in lengths:
        if type(n) is not int or not 0 < n < 2**30:
            raise ValueError("Expected positive integer suffix lengths")
        offsets.append(offsets[-1] + n)
        pairs.append(pairs[-1] + (n + 1) // 2)
    if offsets[-1] >= 2**30 or offsets[-1] * channels >= 2**31:
        raise ValueError("Packed suffix too large for 32-bit indexing")
    return tuple(offsets), pairs


def _cuda_projection(x, packed):
    """Expose a checked contiguous span to the driver without packing a strided row."""
    if not packed or x.is_contiguous():
        # Ordinary batches flatten the batch and head dimensions together.
        return x.contiguous(), (x.size(2) * x.size(3), x.size(3), 1)
    # The packed batch dimension is one. Preserve the storage offset and
    # ignore arbitrary strides on singleton axes, including very large ones.
    shape = x.shape[1:]
    strides = tuple(s if n > 1 else 0 for n, s in zip(shape, x.stride()[1:], strict=True))
    span = 1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
    if span >= 2**31:
        raise ValueError("Packed CUDA projection strides require 32-bit offsets")
    return x.as_strided((span,), (1,)), strides


class PagedExtend:
    """Checked prefix leases reusable across layers and suffix lengths.

    Storage is [2 * layers, columns, kv_heads, width] with alternating K/V
    planes. Row i names exactly ceil(lengths[i] / page_size) physical pages.
    Pages may be shared across rows, including a partially visible last page.
    The caller keeps them pinned and unchanged on the creating stream until
    all reads finish. Publishing the suffix is a separate operation. CUDA
    runs eagerly because graph replay would bypass allocation and lease checks.

    By default every request has the same suffix length, chosen at attend().
    With suffix_lengths, concatenate the specified suffixes in request order
    along the token dimension of a single batch element.
    """

    def __init__(self, storage: Tensor, page_size: int, lengths, pages, *, backend="torch",
                 suffix_lengths=None):
        if type(backend) is not str or backend not in ("torch", "cuda"):
            raise ValueError("Choose torch or cuda for paged extension")
        self._arena = _allocation(storage)
        self._shape = storage.shape
        if storage.size(0) % 2 or not storage.is_contiguous():
            raise ValueError("Expected contiguous inference KV planes")
        if type(page_size) is not int or page_size < 1 or storage.size(1) % page_size:
            raise ValueError("Expected a positive page size dividing the KV arena")
        if backend == "cuda":
            if not storage.is_cuda or torch.version.hip:
                raise ValueError("Paged CUDA extension requires an NVIDIA device")
            if storage.size(-1) > 256 or storage[0].numel() >= 2**31:
                raise ValueError("CUDA requires at most 256 channels and 32-bit plane offsets")

        self._kv = storage
        self._backend = backend
        self._size = page_size
        self._count = storage.size(1) // page_size
        try:
            self._lengths = tuple(lengths)
            rows = tuple(tuple(row) for row in pages)
        except TypeError as exc:
            raise ValueError("Expected prefix lengths and page rows") from exc
        if not self._lengths or len(self._lengths) != len(rows):
            raise ValueError("Each request needs a prefix length and a page row")
        page_limit = min(self._count, 2**31)
        for n, row in zip(self._lengths, rows, strict=True):
            if type(n) is not int or not 0 < n < 2**30 or len(row) != (n - 1) // page_size + 1:
                raise ValueError("Page row must cover exactly the positive prefix length")
            if any(type(page) is not int or not 0 <= page < page_limit for page in row):
                raise ValueError("Invalid physical page")
            if len(set(row)) != len(row):
                raise ValueError("A request cannot use the same physical page twice")

        columns = max(map(len, rows))
        stride = 1 + columns + (2 if suffix_lengths is not None else 0)
        if len(rows) * stride >= 2**31:
            raise ValueError("Page table too large")
        data = [(n, *row, *([-1] * (columns - len(row))))
                for n, row in zip(self._lengths, rows, strict=True)]
        self._offsets = None
        self._pairs = 0
        if suffix_lengths is not None:
            # Exclusive token and query-pair ends let a CUDA block find its
            # request without a per-token map or a device readback per layer.
            channels = storage.size(2) * storage.size(3)
            self._offsets, pairs = _suffix_plan(suffix_lengths, len(rows), channels)
            self._pairs = pairs[-1]
            for i in range(len(rows)):
                data[i] += (self._offsets[i + 1], pairs[i + 1])
        _check_eager(storage.device)
        self._table = torch.tensor(data, device=storage.device, dtype=torch.int32)
        self._stream = torch.cuda.current_stream(storage.device) if storage.is_cuda else None

    @property
    def table_bytes(self):
        return self._table.numel() * self._table.element_size()

    def positions(self):
        """Return the first suffix position in each row as [batch, 1]."""
        return self._table[:, :1].long()

    @torch.inference_mode()
    def attend(self, layer, query, key, value, *, scale, window=None, chunk=None):
        """Attend from [batch, heads, Q, width] to prefix and suffix K/V.

        Packed Q has shape [1, heads, sum(suffix_lengths), width]. K/V
        follow the same layout with kv_heads. Within request i, local query
        t sees through absolute column lengths[i] + t. A sliding window
        includes that column and fixed chunks start at multiples of chunk.
        Positional encoding is already applied. All inputs are read-only.
        """
        # A caller can resize a tensor or its underlying allocation after
        # constructing the table. Recheck both before even copying a view.
        base, end = _allocation(self._kv)
        if ((base, end) != self._arena or self._kv.shape != self._shape
                or self._kv.device != self._table.device or not self._kv.is_contiguous()):
            raise ValueError("KV arena changed after page table construction")
        if self._stream is not None and torch.cuda.current_stream(self._kv.device) != self._stream:
            raise RuntimeError("Use the stream that owns the page table")
        _check_eager(self._kv.device)
        if type(layer) is not int or not 0 <= layer < self._kv.size(0) // 2:
            raise ValueError("Layer index outside the KV arena")
        if any(v is not None and (type(v) is not int or not 0 < v < 2**30) for v in (window, chunk)):
            raise ValueError("Attention limits must be positive integers")
        if type(scale) not in (float, int) or not 0 < scale <= torch.finfo(torch.float32).max:
            raise ValueError("Invalid attention scale")
        for x in (query, key, value):
            lo, hi = _allocation(x)
            if x.device != self._kv.device or x.dtype != self._kv.dtype or (lo < end and base < hi):
                raise ValueError("Expected independent inference projections matching the KV arena")
        packed = self._offsets is not None
        batch = 1 if packed else len(self._lengths)
        kv_heads, width = self._kv.shape[-2:]
        heads, length = query.shape[1:3]
        if packed and length != self._offsets[-1]:
            raise ValueError("Packed query length must match the sum of suffix lengths")
        if (query.size(0) != batch or not heads or heads % kv_heads or not 0 < length < 2**30
                or query.size(-1) != width or key.shape != (batch, kv_heads, length, width)
                or value.shape != key.shape):
            raise ValueError("Expected compatible positive-length GQA projections")

        if query.numel() >= 2**31:
            raise ValueError("Too many output elements for 32-bit indexing")
        if self._stream is not None:
            # launch records its direct arguments. Protect the sources of
            # asynchronous contiguous copies and the torch path as well.
            for x in (query, key, value, self._kv):
                if self._backend == "torch" or (not packed and not x.is_contiguous()):
                    x.record_stream(self._stream)
        keys, values = self._kv[2 * layer:2 * layer + 2].unbind(0)
        if self._backend == "cuda":
            q, qs = _cuda_projection(query, packed)
            k, ks = _cuda_projection(key, packed)
            v, vs = _cuda_projection(value, packed)
            output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
            pairs = self._pairs if packed else batch * ((length + 1) // 2)
            launch("paged_extend", value, heads * pairs, 128,
                   q, k, v, keys, values, self._table, output, heads, kv_heads, length,
                   width, self._size, self._count, self._table.size(1),
                   len(self._lengths) if packed else 0, *qs, *ks, *vs,
                   float(scale), window or 0, chunk or 0)
            return output
        with torch.autocast(device_type=query.device.type, enabled=False):
            return self._reference(query, key, value, keys, values, float(scale), window, chunk)

    def _blocks(self, i, begin, end, keys, values, key, value):
        """Yield bounded [kv_heads, tokens, width] tiles in logical order."""
        n = self._lengths[i]
        for start in range(begin, n, _KV_BLOCK):
            stop = min(start + _KV_BLOCK, n)
            pos = torch.arange(start, stop, device=keys.device)
            pages = self._table[i, 1:].index_select(0, pos // self._size)
            physical = pages.long() * self._size + pos % self._size
            k = keys.index_select(0, physical).transpose(0, 1)
            v = values.index_select(0, physical).transpose(0, 1)
            yield start, stop, k.float(), v.float()
        for start in range(max(begin, n), end, _KV_BLOCK):
            stop = min(start + _KV_BLOCK, end)
            span = slice(start - n, stop - n)
            yield start, stop, key[:, span].float(), value[:, span].float()

    def _reference(self, query, key, value, keys, values, scale, window, chunk):
        _, heads, _, width = query.shape
        kv_heads = key.size(1)
        groups = heads // kv_heads
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        for i, n in enumerate(self._lengths):
            row = i
            if self._offsets is not None:
                row = (0, slice(None), slice(self._offsets[i], self._offsets[i + 1]))
            q_row, k_row, v_row, out_row = query[row], key[row], value[row], output[row]
            length = q_row.size(1)
            for offset in range(0, length, _QUERY_BLOCK):
                count = min(_QUERY_BLOCK, length - offset)
                span = slice(offset, offset + count)
                q = q_row[:, span].float().reshape(kv_heads, groups, count, width)
                total = torch.zeros_like(q)
                mass = q.new_zeros((*q.shape[:-1], 1))
                # A finite floor keeps an initially fully masked row at zero
                # mass without forming -inf - -inf. Self is always visible.
                high = torch.full_like(mass, torch.finfo(torch.float32).min)
                start, end = n + offset, n + offset + count
                positions = torch.arange(start, end, device=query.device)[:, None]
                begin = _first(start, window, chunk)
                common = _first(end - 1, window, chunk)
                for left, right, k, v in self._blocks(i, begin, end, keys, values, k_row, v_row):
                    scores = torch.bmm(q.flatten(1, 2), k.transpose(1, 2)).view(
                        kv_heads, groups, count, -1)
                    scores.mul_(scale)
                    # Interior tiles are visible to the entire query block.
                    edge = left < common or right > start + 1
                    if edge:
                        columns = torch.arange(left, right, device=query.device)
                        visible = columns <= positions
                        if window:
                            visible &= positions - columns < window
                        if chunk:
                            visible &= columns // chunk == positions // chunk
                        scores.masked_fill_(~visible, -torch.inf)

                    peak = torch.maximum(high, scores.amax(-1, keepdim=True))
                    keep = (high - peak).exp()
                    weights = (scores - peak).exp()
                    if edge:
                        # A masked zero times a poisoned value is still NaN.
                        # Exclude it before the product, only on boundary tiles.
                        safe = v[:, None].masked_fill(~visible[..., None], 0.)
                        update = (weights.transpose(1, 2) @ safe).transpose(1, 2)
                    else:
                        update = torch.bmm(weights.flatten(1, 2), v).view_as(q)
                    total.mul_(keep).add_(update)
                    mass.mul_(keep).add_(weights.sum(-1, keepdim=True))
                    high = peak
                out_row[:, span] = (total / mass).reshape(heads, count, width)
        return output
