"""CUDA linear cross entropy with one reusable FP32 score tile.

https://arxiv.org/abs/2411.09009
https://arxiv.org/abs/1805.02867
"""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..cuda.runtime import launch


def _project(x, weight, workspace):
    scores = workspace[:len(x) * len(weight)].view(len(x), len(weight))
    return torch.mm(x, weight.T, out=scores)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, rows, cols):
        loss = hidden.new_empty(len(labels), dtype=torch.float32)
        state = loss.new_empty((len(labels), 2))
        ctx.save_for_backward(hidden, weight, labels, state)
        ctx.tile = rows, cols
        if not len(labels):
            return loss

        workspace = loss.new_empty(rows * cols)
        with torch.autocast("cuda", enabled=False):
            for start in range(0, len(weight), cols):
                w = weight[start:start + cols].float()
                for row in range(0, len(hidden), rows):
                    block = slice(row, row + rows)
                    scores = _project(hidden[block].float(), w, workspace)
                    launch("linear_ce_forward", scores, len(scores), 256, scores, labels[block],
                           state[block], loss[block], start, len(w), len(weight))
                del w
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden, weight, labels, state = ctx.saved_tensors
        rows, cols = ctx.tile
        dx = torch.empty_like(hidden, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight, memory_format=torch.contiguous_format) if ctx.needs_input_grad[1] else None
        if not len(labels):
            return dx, None if dw is None else dw.zero_(), None, None, None

        grad = grad.resolve_neg().contiguous()
        workspace = state.new_empty(rows * cols)
        with torch.autocast("cuda", enabled=False):
            # Visit all tokens before rounding a weight gradient tile to its
            # storage dtype. No full FP32 copy of a low-precision head is needed.
            for start in range(0, len(weight), cols):
                columns = slice(start, start + cols)
                w = weight[columns].float()
                if dw is not None:
                    acc = dw[columns] if dw.dtype == torch.float32 else torch.empty_like(w)
                parts = (len(w) + 1023) // 1024
                for row in range(0, len(hidden), rows):
                    block = slice(row, row + rows)
                    x = hidden[block].float()
                    scores = _project(x, w, workspace)
                    launch("linear_ce_backward", scores, len(x) * parts, 256, scores, labels[block],
                           state[block], grad[block], start, len(w), parts)
                    if dx is not None:
                        dx[block].addmm_(scores, w, beta=int(start != 0))
                    if dw is not None:
                        acc.addmm_(scores.T, x, beta=int(row != 0))
                    del x
                if dw is not None:
                    if dw.dtype != torch.float32:
                        dw[columns].copy_(acc)
                    del acc
                del w
        return dx, dw, None, None, None


def linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
    token_chunk_size: int = 256,
    vocab_chunk_size: int = 4096,
    reduction: str = "mean",
) -> Tensor:
    """Project [..., D] against [V, D] and score aligned int64 targets on CUDA.

    FP16, BF16 and FP32 inputs may be mixed. Both passes run FP32 matmuls
    with autocast disabled. Mean excludes ignored tokens. Empty and fully
    ignored inputs give differentiable zeros. Only first derivatives are supported.
    """
    if hidden.ndim < 2 or weight.ndim != 2 or not weight.numel() or hidden.size(-1) != weight.size(1):
        raise ValueError("Expected features [..., D] and a nonempty projection [V, D]")
    if targets.shape != hidden.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("Expected one aligned int64 target per hidden vector")
    if any(t.device != hidden.device for t in (weight, targets)):
        raise ValueError("Features, projection and targets must share a device")
    if any(t.dtype not in (torch.float32, torch.float16, torch.bfloat16) for t in (hidden, weight)):
        raise TypeError("Expected FP32, FP16 or BF16 features and projection")
    if any(type(n) is not int or n < 1 for n in (token_chunk_size, vocab_chunk_size)):
        raise ValueError("Both tile dimensions must be positive integers")
    if type(ignore_index) is not int or not -(2**63) <= ignore_index < 2**63:
        raise ValueError("Expected an int64 ignore index")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("Expected mean, sum or none")
    if not hidden.is_cuda or torch.version.hip:
        raise RuntimeError("linear_cross_entropy requires an NVIDIA CUDA device")

    flat = targets.reshape(-1)
    active = flat.ne(ignore_index).nonzero(as_tuple=True)[0]
    labels = flat.index_select(0, active)
    if ((labels < 0) | (labels >= len(weight))).any():
        raise ValueError("Target outside the vocabulary")
    rows = min(token_chunk_size, len(labels))
    cols = min(vocab_chunk_size, len(weight))
    if max(len(weight), rows * cols, 2 * rows) >= 2**31:
        raise ValueError("Vocabulary and CUDA work tiles must fit signed 32-bit indexing")
    x = hidden.reshape(-1, hidden.size(-1))
    if len(labels) != len(x):
        x = x.index_select(0, active)
    losses = _LinearCE.apply(x, weight, labels, rows, cols)
    if reduction == "none":
        if len(labels) != len(flat):
            losses = losses.new_zeros(flat.shape).index_copy_(0, active, losses)
        return losses.view_as(targets)
    total = losses.sum()
    return total if reduction == "sum" else total / max(1, len(labels))
