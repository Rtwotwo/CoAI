"""Launch split-KV attention for single-token shared-prompt decoding.

Only shared_prefix_attention dispatches here, after checking the complete
projection shapes, masks, dtypes and history ownership. The CUDA entry
point never sees caller-provided row offsets. Its metadata comes from
validated tensor shapes or live, host-managed page leases.

https://arxiv.org/abs/2402.05099
https://flashinfer.ai/2024/02/02/cascade-inference.html
"""

from itertools import accumulate

import torch

from ...nn.branch_pages import PageHistory
from ..cuda.runtime import launch


def _strided_storage(tensor):
    """Pass the bounding span and logical strides without copying prompt KV.

    The driver wrapper passes the pointer at the tensor's storage offset.
    A slice of a packed cache may contain gaps. The CUDA kernel reads only
    logical elements of that slice and uses separate K and V strides.
    """
    if not tensor.numel():
        return None, (0, 0, 0)
    if tensor.stride(-1) != 1 or tensor.is_neg() or any(s < 0 for s in tensor.stride()):
        raise ValueError("CUDA prefix storage requires positive channel order and unit channel stride")
    strides = tuple(s if n > 1 else 0 for n, s in zip(tensor.shape, tensor.stride(), strict=True))
    elements = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, strides, strict=True))
    if elements >= 2 ** 31:
        raise ValueError("CUDA prompt strides must fit signed 32-bit offsets")
    return tensor.as_strided((elements,), (1,)), strides[:3]


def _private_storage(private, lengths, device):
    """Pack previous answers in token-major order without padding to the longest row."""
    if not lengths or not max(lengths):
        return None, None, None, 0

    def pack(name):
        # Each view starts with a singleton owner axis. The private part
        # can have length zero when a local window has just evicted a row.
        return torch.cat([layer[name][0].transpose(0, 1) for layer in private], dim=0).contiguous()

    uniform = lengths[0] if min(lengths) == max(lengths) else 0
    offsets = None if uniform else torch.tensor(
        list(accumulate(lengths, initial=0)), device=device, dtype=torch.int32,
    )
    return pack("key"), pack("value"), offsets, uniform


def _decode(query, key, value, prefix_key, prefix_value, prefix_mask, suffix_mask,
            private, lengths, scale, softcap, window, window_prefix):
    """Use one warp per head and partition, followed by a stable FP32 merge."""
    batch, choices, heads, time, width = query.shape
    kv_heads, history = prefix_key.shape[1:3]
    if time != 1 or not query.is_cuda or torch.version.hip:
        raise ValueError("The CUDA shared decoder requires one new token on an NVIDIA GPU")
    if width > 256 or value.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("CUDA shared decoding supports FP32, FP16 or BF16 and head widths up to 256")
    if torch.is_grad_enabled():
        tensors = (query, key, value, prefix_key, prefix_value)
        if isinstance(private, PageHistory):
            saved = (private.pool.key, private.pool.value)
        else:
            saved = (row[name] for row in private or () for name in ("key", "value"))
        if any(x.requires_grad for x in tensors) or any(x.requires_grad for x in saved):
            raise ValueError("CUDA shared decoding is inference-only. Use the torch backend for gradients")
    rows = batch * choices * heads
    longest = max(lengths, default=0)
    if (rows * (width + 2) >= 2 ** 31 or history + longest >= 2 ** 30
            or sum(lengths) * kv_heads * width >= 2 ** 31):
        raise ValueError("CUDA shared decoding requires signed 32-bit tensor indexing")
    prompt_k, strides_k = _strided_storage(prefix_key)
    prompt_v, strides_v = _strided_storage(prefix_value)
    if isinstance(private, PageHistory):
        # A single small metadata transfer replaces two host-driven
        # concatenations of every retained K/V token on every step.
        offsets, uniform = None, 0
        prior_k, prior_v = private.pool.key, private.pool.value
        table = private.table()
        # Combined metadata interleaves layers in each request row. Give
        # the driver a contiguous bounding span and keep the row stride.
        stride, page_size = table.stride(0), private.pool.page_size
        table_width, num_pages = table.size(1), private.pool.max_pages
        span = (table.size(0) - 1) * stride + table_width
        table = table.as_strided((span,), (1,))
    else:
        prior_k, prior_v, offsets, uniform = _private_storage(private, lengths, query.device)
        table, stride, page_size, table_width, num_pages = None, 0, 0, 0, 0
    visible = history + longest + 1
    if window and window_prefix:
        visible = min(visible, window)
    # Bound the split count by the visible work and a target scratch
    # budget of 8 MiB. Every head needs at least one partial result.
    splits = max(1, min(64, (visible + 63) // 64, (2 << 20) // (rows * (width + 2))))
    partials = torch.empty((rows, splits, width + 2), device=query.device, dtype=torch.float32)
    output = torch.empty(query.shape, device=value.device, dtype=value.dtype)
    launch(
        "branch_partial", value, (rows * splits + 3) // 4, 128,
        query.contiguous(), key.contiguous(), value.contiguous(), prompt_k, prompt_v,
        prefix_mask.contiguous(), suffix_mask.contiguous(), prior_k, prior_v, offsets,
        table, stride, page_size, table_width, num_pages, partials,
        rows, choices, heads, kv_heads, width, history, uniform, splits, int(query.dtype == torch.float32),
        *strides_k, *strides_v, float(scale), float(softcap or 0.), min(window or 0, 2 ** 30), int(window_prefix),
    )
    launch("branch_merge", value, (rows + 3) // 4, 128, partials, output, rows, splits, width)
    return output
