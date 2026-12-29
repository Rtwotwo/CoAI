"""Native online attention over a normalized latent and a shared position key.

The packed key doubles as the value through a prefix slice. The softmax
state is reduced across history partitions in FP32 following Flash-Decoding.
This operator runs on contiguous floating-point data and has no dependencies
on the upstream FlashMLA build, paged cache format or quantized layouts.

References
----------
https://arxiv.org/abs/2405.04434
https://crfm.stanford.edu/2023/10/12/flashdecoding.html
https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
"""

import math

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..cuda.runtime import launch


def _partitions(rows: int, length: int, splits: int | None) -> int:
    """Split long reads when the row count alone offers few parallel CTAs."""
    if splits is None:
        return min(16, (length + 1023) // 1024, (192 + rows - 1) // rows)
    if type(splits) is not int or not 1 <= splits <= min(length, 32):
        raise ValueError("Expected 1 to 32 nonempty history partitions")
    return splits


class _PackedRead(torch.autograd.Function):
    """Retain normalizers and unrounded outputs only for first-order VJPs."""

    @staticmethod
    def forward(ctx, query, memory, mask, rank, scale, splits, training):
        batch, heads, steps, width = query.shape
        length = memory.size(2)
        rows = batch * heads * steps
        stride = 0 if mask is None or mask.size(0) == 1 else steps * length
        geometry = (heads, steps, length, width, rank, stride)
        result = query.new_empty(batch, heads, steps, rank)
        saved = query.new_empty(rows, rank + 2, dtype=torch.float32) if training else None
        partial = None
        if splits > 1:
            partial = query.new_empty(rows, splits, rank + 2, dtype=torch.float32)
        if width == 576 and rank == 512 and splits == 1 and rows >= 512:
            launch("mla_wide", query, (rows + 3) // 4, 128, query, memory, mask, result, saved,
                   heads, steps, length, stride, rows, scale)
        else:
            launch("mla_forward", query, rows * splits, 256, query, memory, mask,
                   result, saved, partial, *geometry, splits, scale)
        if partial is not None:
            launch("mla_merge", query, rows, 128, partial, result, saved, rank, splits)
        if training:
            ctx.save_for_backward(query, memory, mask, saved)
            ctx.geometry = geometry
            ctx.scale = scale
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, memory, mask, saved = ctx.saved_tensors
        batch = query.size(0)
        rows = saved.size(0)
        incoming = grad.contiguous()
        delta = query.new_empty(rows, dtype=torch.float32)
        dq = torch.empty_like(query) if ctx.needs_input_grad[0] else None
        dm = torch.empty_like(memory) if ctx.needs_input_grad[1] else None
        # The row-wise launch also computes dO dot O for the shared KV pass.
        launch("mla_query_vjp", query, rows, 256, query, memory, mask, incoming,
               saved, delta, dq, *ctx.geometry, ctx.scale)
        if dm is not None:
            tokens = batch * memory.size(2)
            launch("mla_memory_vjp", query, (tokens + 3) // 4, 128, query, memory, mask,
                   incoming, saved, delta, dm, batch, *ctx.geometry, ctx.scale)
        return dq, dm, None, None, None, None, None


def cuda_mla_read(
    query: Tensor,
    memory: Tensor,
    *,
    rank: int,
    scale: float,
    visible: Tensor | None = None,
    splits: int | None = None,
) -> Tensor:
    """Return [B,H,Q,R] weighted latents before the head value projection.

    Args:
        query: Absorbed addresses [B,H,Q,D] where D = R + positional width.
        memory: Packed normalized codes and positional keys [B,1,S,D].
        rank: Value prefix R, between 1 and min(512, D). D is at most 576.
        scale: Positive FP32 multiplier from the original query geometry.
        visible: Optional complete boolean visibility [1 or B,1,Q,S]. If
            omitted, queries are right-aligned and causal. If provided, it
            replaces causality. An empty row has zero output and gradients.
        splits: Number of nonempty history partitions, at most 32. Automatic
            selection bounds the temporary FP32 records by 16 per row.

    Queries and memory must share an NVIDIA CUDA device and a floating type
    (FP32, FP16 or BF16). Inputs and scaled dot products must be finite in
    FP32. Noncontiguous inputs are copied once. The two backward kernels
    recompute probabilities and sum both gradient paths into the latent.
    Higher derivatives, dropout and attention maps require the eager path.
    """
    if query.ndim != 4 or memory.ndim != 4:
        raise ValueError("Expected rank-four MLA addresses and memory")
    batch, heads, steps, width = query.shape
    length = memory.size(2)
    if (min(batch, heads, steps, length, width) < 1 or width > 576
            or memory.shape != (batch, 1, length, width)
            or type(rank) is not int or not 1 <= rank <= min(512, width)):
        raise ValueError("Invalid packed MLA geometry")
    if (query.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or memory.dtype != query.dtype or memory.device != query.device):
        raise ValueError("Expected matching FP32, FP16 or BF16 data on one device")
    if (type(scale) not in (float, int) or not math.isfinite(scale)
            or not torch.finfo(torch.float32).tiny <= scale <= torch.finfo(torch.float32).max):
        raise ValueError("Expected a positive normal FP32 score scale")
    if visible is None:
        if steps > length:
            raise ValueError("Right-aligned queries require at least as many keys")
    elif (visible.ndim != 4 or visible.dtype != torch.bool or visible.size(0) not in (1, batch)
          or visible.shape[1:] != (1, steps, length) or visible.device != query.device):
        raise ValueError("Expected boolean visibility [1 or B,1,Q,S] on the query device")
    rows = batch * heads * steps
    count = _partitions(rows, length, splits)
    sizes = (query.numel(), memory.numel(), rows * count * (rank + 2),
             0 if visible is None else visible.numel())
    if max(sizes) >= 2**31 - 8:
        raise ValueError("MLA requires 32-bit indexable inputs and workspace")
    if not query.is_cuda or torch.version.hip:
        raise RuntimeError("cuda_mla_read requires an NVIDIA CUDA device")
    training = torch.is_grad_enabled() and (query.requires_grad or memory.requires_grad)
    mask = None if visible is None else visible.contiguous()
    return _PackedRead.apply(query.contiguous(), memory.contiguous(), mask, rank, float(scale), count, training)
