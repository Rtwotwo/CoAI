"""Scatter all layers of a right-padded prefill into a paged KV arena.

References
https://arxiv.org/abs/2309.06180
https://github.com/vllm-project/vllm/blob/v0.11.0/csrc/cache_kernels.cu
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html
https://docs.pytorch.org/docs/stable/generated/torch.autograd.graph.increment_version.html
"""

import torch
from torch import Tensor

from ..cuda.runtime import launch


def _allocation(x: Tensor) -> tuple[int, int]:
    """Check the entire strided view and return its backing byte interval."""
    if (type(x) is not Tensor or x.layout != torch.strided or x.is_nested or x.ndim != 4
            or not x.numel() or x.requires_grad or x.is_neg() or x.is_conj()
            or (hasattr(Tensor, "has_names") and x.has_names())
            or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or x.device.type not in ("cpu", "cuda")):
        raise ValueError("Expected dense four-dimensional inference KV tensors")
    # numel alone cannot bound a sliced view. Check even a storage that was
    # resized after view creation, before extracting any launch addresses.
    strides = x.stride()
    if min(strides) < 0:
        raise ValueError("Negative KV strides are unsupported")
    extent = 1 + sum((n - 1) * s for n, s in zip(x.shape, strides))
    buf = x.untyped_storage()
    try:
        base = buf.data_ptr()
    except RuntimeError as exc:
        raise ValueError("Expected materialized KV storage") from exc
    size = x.element_size()
    if not base or base % size or (x.storage_offset() + extent) * size > buf.nbytes():
        raise ValueError("KV view exceeds its backing storage or is misaligned")
    return base, base + buf.nbytes()


def _writable_pages(lengths, destinations, width, page_size, capacity):
    """Validate the whole transaction before either backend starts copying."""
    if type(destinations) is not tuple or len(destinations) != len(lengths):
        raise ValueError("Expected one destination tuple per request")
    used = set()
    pages = []
    for row, (length, ids) in enumerate(zip(lengths, destinations)):
        if type(length) is not int or not 0 < length <= width:
            raise ValueError("Expected positive prompt lengths within the padded width")
        if type(ids) is not tuple or len(ids) != (length + page_size - 1) // page_size:
            raise ValueError("Destination count must cover exactly the visible prompt")
        for logical, page in enumerate(ids):
            if type(page) is not int or not -1 <= page < capacity:
                raise ValueError("Invalid physical destination page")
            if page == -1:
                continue
            if page in used:
                raise ValueError("Writable destination pages must be unique across the batch")
            used.add(page)
            start = logical * page_size
            pages.append((row, start, page * page_size, min(page_size, length - start)))
    return pages


def _scatter_cuda(storage, planes, pages):
    _, columns, heads, dim = storage.shape
    channels = heads * dim
    # Stripe large pages across blocks, aiming for four scalars per thread.
    stripes = (max(p[3] for p in pages) * channels + 1023) // 1024
    blocks = len(planes) * len(pages) * stripes
    if blocks >= 2**31 or 4 * len(pages) + 5 * len(planes) >= 2**31:
        raise ValueError("CUDA scatter grid or page table too large")

    with torch.cuda.device(storage.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA graph capture cannot retain temporary prompt pointers")
        # This table is private to one call. A single nonblocking upload on
        # the launch stream keeps both the page map and plane addresses fresh.
        data = [v for page in pages for v in page]
        for x in planes:
            data.extend((x.data_ptr(), *x.stride()))
        host = torch.tensor(data, dtype=torch.int64, device="cpu", pin_memory=True)
        table = host.to(storage.device, non_blocking=True)
        # The arena can exceed 2**31 elements across layers. Pass its first
        # contiguous plane as the base and use 64-bit inter-plane offsets.
        launch("paged_scatter", storage, blocks, 256, storage[0], table,
               len(pages), stripes, columns * channels, channels, dim)
        torch.autograd.graph.increment_version(storage)


@torch.inference_mode()
def scatter_prompt_pages(storage: Tensor, planes: tuple[Tensor, ...], page_size: int,
                         lengths: tuple[int, ...], destinations: tuple[tuple[int, ...], ...],
                         *, backend="torch", source_offsets: tuple[int, ...] | None = None) -> None:
    """Copy visible KV into private pages, leaving shared pages and tails intact.

    Storage is contiguous [2 * layers, columns, kv_heads, dim]. Each K/V
    plane is [batch, kv_heads, padded_width, dim] in the same plane order.
    Offsets, slices and broadcast strides are allowed. Each positive length
    needs ceil(length / page_size) page IDs. Use -1 to skip a logical page.
    Every other ID grants exclusive write access to one physical page.

    For packed suffixes pass source_offsets, one increasing start per row,
    with all planes shaped [1, kv_heads, total, dim]. The corresponding
    lengths count writable source positions. Gaps may contain recomputed
    positions at the end of a borrowed page. No destination may read those
    positions or extend into a neighboring request.

    Both backends accept FP32, FP16 and BF16. CUDA uses the current stream.
    The caller orders producers and consumers and keeps page leases valid
    until the copies finish. The native backend requires eager NVIDIA CUDA.
    """
    if type(backend) is not str or backend not in ("torch", "cuda"):
        raise ValueError("Choose torch or cuda for prompt scatter")
    base, end = _allocation(storage)
    count, columns, heads, dim = storage.shape
    if count % 2 or not storage.is_contiguous():
        raise ValueError("Expected contiguous pairs of key and value planes")
    if type(page_size) is not int or not 0 < page_size < 2**30 or columns % page_size:
        raise ValueError("Expected a positive page size dividing the KV arena")
    if columns >= 2**30 or columns * heads * dim >= 2**31:
        raise ValueError("KV arena requires 32-bit plane indexing")
    if backend == "cuda" and (not storage.is_cuda or torch.version.hip):
        raise ValueError("CUDA prompt scatter requires an NVIDIA device")
    if type(planes) is not tuple or len(planes) != count:
        raise ValueError("Expected a tuple of all K/V planes")
    if type(lengths) is not tuple or not lengths:
        raise ValueError("Expected a nonempty tuple of prompt lengths")
    batch = len(lengths) if source_offsets is None else 1

    for i, x in enumerate(planes):
        lo, hi = _allocation(x)
        if i == 0:
            width = x.size(2)
        if (x.shape != (batch, heads, width, dim) or x.device != storage.device
                or x.dtype != storage.dtype or width >= 2**30 or x.numel() >= 2**31):
            raise ValueError("Expected matching batched KV planes with 32-bit sizes")
        # Also catches independently wrapped buffers with different bases.
        if lo < end and base < hi:
            raise ValueError("Prompt planes must not alias the KV arena")

    pages = _writable_pages(lengths, destinations, width, page_size, columns // page_size)
    if source_offsets is not None:
        if type(source_offsets) is not tuple or len(source_offsets) != len(lengths):
            raise ValueError("Expected one packed offset per prompt")
        stop = 0
        for start, length in zip(source_offsets, lengths, strict=True):
            if type(start) is not int or start < stop or start + length > width:
                raise ValueError("Expected ordered, disjoint packed source spans within the KV planes")
            stop = start + length
        # Use the same scatter ABI and pointer table as a one-row prefill.
        # Only the mapping from logical pages to source columns changes.
        pages = [(0, source_offsets[row] + start, dst, n) for row, start, dst, n in pages]
    if not pages:
        return
    if storage.is_cuda:
        # The launcher only sees the table and output. Pin indirect inputs
        # to the consumer stream, including views owned by another stream.
        stream = torch.cuda.current_stream(storage.device)
        for x in planes:
            x.record_stream(stream)
    if backend == "cuda":
        _scatter_cuda(storage, planes, pages)
        return

    if storage.is_cuda:
        storage.record_stream(stream)
    for i, x in enumerate(planes):
        for row, start, dst, n in pages:
            storage[i, dst:dst + n].copy_(x[row, :, start:start + n].transpose(0, 1))
