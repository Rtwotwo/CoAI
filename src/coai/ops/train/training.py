"""Differentiable training primitives with explicit PyTorch and CUDA implementations."""
# Gated activations reference: https://arxiv.org/abs/2002.05202
# Rotary pairs reference: https://arxiv.org/abs/2104.09864

import math

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from ..cuda.runtime import launch


def _check(backend, x, *others):
    if backend not in ("torch", "cuda"):
        raise ValueError("Use torch or cuda")
    if not x.is_floating_point() or not x.numel() or not x.ndim:
        raise ValueError("Expected nonempty floating-point tensors")
    if any(t.device != x.device or t.dtype != x.dtype or t.shape != x.shape for t in others):
        raise ValueError("Tensor shapes, devices and dtypes must match")
    if backend == "cuda" and not x.is_cuda:
        raise RuntimeError("The CUDA backend requires a CUDA device")


def _blocks(count):
    return (count + 255) // 256


class _Gated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, gelu):
        out = torch.empty_like(gate)
        ctx.save_for_backward(gate, up)
        ctx.gelu = gelu
        launch("gate_forward", gate, _blocks(gate.numel()), 256, gate, up, out, gate.numel(), gelu)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        left, right = torch.empty_like(gate), torch.empty_like(up)
        launch("gate_backward", gate, _blocks(gate.numel()), 256, gate, up, grad.contiguous(),
               left, right, gate.numel(), ctx.gelu)
        return left, right, None


def gated_activation(gate: Tensor, up: Tensor, *, activation="silu", backend="torch") -> Tensor:
    """Compute SwiGLU or tanh-approximated GeGLU, with one rounding at the output."""
    _check(backend, gate, up)
    if activation not in ("silu", "gelu_tanh"):
        raise ValueError("Expected silu or gelu_tanh")
    if backend == "cuda":
        return _Gated.apply(gate.contiguous(), up.contiguous(), int(activation == "gelu_tanh"))
    work = gate.float() if gate.element_size() < 4 else gate
    activated = F.silu(work) if activation == "silu" else F.gelu(work, approximate="tanh")
    return (activated * up).to(gate.dtype)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip, gain, eps):
        width = gain.numel()
        rows = x.numel() // width
        residual, output = torch.empty_like(x), torch.empty_like(x)
        inverse = torch.empty(rows, dtype=torch.float32, device=x.device)
        launch("norm_forward", x, rows, 256, x, skip, gain, residual, output, inverse, width, eps)
        ctx.save_for_backward(residual, gain, inverse)
        return residual, output

    @staticmethod
    @once_differentiable
    def backward(ctx, direct, grad):
        residual, gain, inverse = ctx.saved_tensors
        rows, width = inverse.numel(), gain.numel()
        dx, dw = torch.empty_like(residual), torch.empty_like(gain)
        grad = grad.contiguous()
        launch("norm_backward", residual, rows, 256, residual, gain, inverse,
               direct.contiguous(), grad, dx, width)
        launch("gain_backward", residual, _blocks(width), 256, residual, inverse, grad, dw, rows, width)
        return dx, dx, dw, None


def fused_add_rms_norm(x: Tensor, skip: Tensor, gain: Tensor, eps=1e-6, *, backend="torch"):
    """Return the rounded residual sum and its scaled RMS-normalized representation."""
    _check(backend, x, skip)
    if (gain.shape != (x.size(-1),) or gain.dtype != x.dtype or gain.device != x.device
            or not 0 < eps < math.inf):
        raise ValueError("Expected a matching channel gain and positive finite epsilon")
    if backend == "cuda":
        return _Norm.apply(x.contiguous(), skip.contiguous(), gain.contiguous(), float(eps))
    residual = x + skip
    work = residual.float() if residual.element_size() < 4 else residual
    return residual, (work * torch.rsqrt(work.square().mean(-1, keepdim=True) + eps) * gain).to(x.dtype)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, labels):
        losses = torch.empty_like(labels, dtype=torch.float32)
        maxima, denom = torch.empty_like(losses), torch.empty_like(losses)
        launch("xent_forward", scores, labels.numel(), 256, scores, labels, losses, maxima, denom, scores.size(-1))
        ctx.save_for_backward(scores, labels, maxima, denom)
        return losses

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        scores, labels, maxima, denom = ctx.saved_tensors
        dx = torch.empty_like(scores)
        launch("xent_backward", scores, labels.numel(), 256, scores, labels, maxima, denom,
               grad.contiguous(), dx, scores.size(-1))
        return dx, None


def token_cross_entropy(logits: Tensor, labels: Tensor, *, reduction="mean", backend="torch"):
    """Cross entropy on aligned targets. Shift causal labels before calling.

    All ignored targets yield a differentiable zero. The custom backward saves
    only row statistics in addition to the original score and target tensors.
    """
    _check(backend, logits)
    if labels.dtype != torch.long or labels.shape != logits.shape[:-1] or labels.device != logits.device:
        raise ValueError("Expected aligned int64 targets on the score device")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("Expected none, mean or sum")
    active = labels.ne(-100)
    if (active & ((labels < 0) | (labels >= logits.size(-1)))).any():
        raise ValueError("Target outside the vocabulary")
    if backend == "cuda":
        losses = _CrossEntropy.apply(logits.contiguous(), labels.contiguous())
    else:
        scores = logits.float() if logits.element_size() < 4 else logits
        losses = F.cross_entropy(scores.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                 reduction="none").view_as(labels)
    if reduction == "none":
        return losses
    total = losses.sum()
    return total if reduction == "sum" else total / active.sum().clamp_min(1)


def _rotate_cuda(x, cos, sin, adjacent, inverse):
    batch, heads, length, width = x.shape
    half = cos.size(-1)
    pairs = batch * heads * length * half
    out = torch.empty_like(x) if width == 2 * half else x.clone()
    launch("rotate_pairs", x, _blocks(pairs), 256, x, cos, sin, out, pairs, heads, length,
           width, half, int(cos.size(0) == 1), int(adjacent), int(inverse))
    return out


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, adjacent):
        ctx.save_for_backward(cos, sin)
        ctx.adjacent = adjacent
        return _rotate_cuda(x, cos, sin, adjacent, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _rotate_cuda(grad.contiguous(), *ctx.saved_tensors, ctx.adjacent, True), None, None, None


def rotary_pairs(x: Tensor, cosine: Tensor, sine: Tensor, *, adjacent=False, backend="torch"):
    """Apply fixed phases [1 or B, T, R/2] to the first R channels of [B,H,T,D].

    Use adjacent=True for interleaved pairs and False for split halves.
    Gradients propagate to x. The CUDA kernel assumes fixed phase tables.
    """
    _check(backend, x)
    if (x.ndim != 4 or cosine.ndim != 3 or cosine.size(0) not in (1, x.size(0))
            or cosine.size(1) != x.size(2) or not 0 < 2 * cosine.size(-1) <= x.size(-1)
            or sine.shape != cosine.shape or any(
                t.device != x.device or not t.is_floating_point() for t in (sine, cosine))):
        raise ValueError("Invalid rotary phase layout")
    if backend == "cuda":
        if cosine.requires_grad or sine.requires_grad:
            raise ValueError("Trainable phases require the torch implementation")
        return _Rotate.apply(x.contiguous(), cosine.float().contiguous(), sine.float().contiguous(), adjacent)
    end = 2 * cosine.size(-1)
    part = x[..., :end]
    left, right = part.unflatten(-1, (-1, 2)).unbind(-1) if adjacent else part.chunk(2, -1)
    c, s = cosine[:, None], sine[:, None]
    a, b = left * c - right * s, left * s + right * c
    rotated = torch.stack((a, b), -1).flatten(-2) if adjacent else torch.cat((a, b), -1)
    return torch.cat((rotated.to(x.dtype), x[..., end:]), -1)
