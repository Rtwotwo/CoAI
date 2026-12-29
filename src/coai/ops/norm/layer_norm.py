"""Explicit CUDA LayerNorm for trainable Transformer and JEPA blocks.

Algorithm: https://arxiv.org/abs/1607.06450
Gradients use the centered projection of dY * gamma and a two-stage
channel reduction. Affine parameters may be FP32 under mixed precision.
"""

import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..cuda.runtime import launch


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps):
        width = x.size(-1)
        rows = x.numel() // width
        y = torch.empty_like(x)
        stats = x.new_empty((2, rows), dtype=torch.float32)
        launch("ln_forward", x, rows, 256, x, gamma, beta, y, stats[0], stats[1], width, eps)
        ctx.save_for_backward(x, gamma, stats)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gamma, stats = ctx.saved_tensors
        width, rows = x.size(-1), stats.size(1)
        grad = grad.contiguous()
        dx = dg = db = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            launch("ln_dx", x, rows, 256, x, grad, gamma, stats[0], stats[1], dx, width)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            stripes = min(64, (rows + 63) // 64)
            chunks = stats.new_empty((stripes, 2, width))
            launch("ln_affine_partial", x, ((width + 31) // 32) * stripes, 256,
                   x, grad, stats[0], stats[1], chunks, rows, width, stripes)
            if stripes > 1:
                result = stats.new_empty((2, width))
                launch("ln_affine_finish", x, (2 * width + 255) // 256, 256,
                       chunks, result, width, stripes)
            else:
                result = chunks[0]
            if ctx.needs_input_grad[1]:
                dg = result[0]
            if ctx.needs_input_grad[2]:
                db = result[1]
        return dx, dg, db, None


def layer_norm(x, weight, bias, eps=1e-5, *, backend="torch"):
    """Apply affine normalization to the last dimension, with population variance.

    CUDA saves two FP32 scalars per row for first-order backward. The
    channel-gradient scratch space is bounded by 128 floats per feature.
    Choose the torch backend when higher-order derivatives are required.
    """
    if (not x.ndim or not x.numel() or weight.shape != (x.size(-1),) or bias.shape != weight.shape
            or x.device != weight.device or x.device != bias.device or weight.dtype != bias.dtype
            or not x.is_floating_point() or weight.dtype not in (x.dtype, torch.float32)
            or not 0 < eps < math.inf):
        raise ValueError("Expected aligned feature vectors and positive finite epsilon")
    if backend == "torch":
        return F.layer_norm(x, weight.shape, weight, bias, eps)
    if backend != "cuda":
        raise ValueError("Unknown normalization backend")
    if not x.is_cuda:
        raise RuntimeError("CUDA LayerNorm requires NVIDIA device tensors")
    if (x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or x.numel() >= 2**31 or x.size(-1) >= 2**24 or not 1.18e-38 <= eps <= 3.4e38):
        raise ValueError("Unsupported precision, epsilon or CUDA index range")
    return _LayerNorm.apply(x.contiguous(), weight.float().contiguous(), bias.float().contiguous(), float(eps))


class CUDALayerNorm(nn.LayerNorm):
    """Single-axis affine LayerNorm with explicit CUDA execution."""

    def forward(self, input):
        if self.bias is None or self.weight is None or len(self.normalized_shape) != 1:
            raise ValueError("Expected an affine one-dimensional LayerNorm with bias")
        return layer_norm(input, self.weight, self.bias, self.eps, backend="cuda")


def enable_cuda_layer_norm(model: nn.Module) -> int:
    """Replace plain affine child norms in-place, preserving optimizer references.

    This opt-in transformation leaves subclasses, tied aliases, multi-axis
    norms and non-affine normalization intact semantically. Aliased children
    receive a single shared replacement. Apply before installing module
    hooks, graph capture or distributed wrappers. Returns the count of
    unique replacements. Repeated calls on the same model are idempotent.
    """
    replacements = {}
    for parent in list(model.modules()):
        for name, child in list(parent._modules.items()):
            if (type(child) is not nn.LayerNorm or len(child.normalized_shape) != 1
                    or child.weight is None or child.bias is None):
                continue
            if child not in replacements:
                new = CUDALayerNorm(child.normalized_shape, eps=child.eps, device="meta")
                new.weight = child.weight
                new.bias = child.bias
                replacements[child] = new.train(child.training)
            setattr(parent, name, replacements[child])
    return len(replacements)
