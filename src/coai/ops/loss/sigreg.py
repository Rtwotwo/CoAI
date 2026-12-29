"""Unnormalized empirical characteristic functions for sliced normality tests.

References
----------
LeJEPA, https://arxiv.org/abs/2511.08544
LeWM, https://arxiv.org/abs/2603.19312

Keep the frequency grid outside this operator. A caller can combine unequal
sample counts, then form a single nonlinear statistic from the two sums.
"""

import torch
from torch import Tensor

from ..cuda.runtime import launch


def _eager(values, frequencies):
    phase = values.unsqueeze(-1) * frequencies
    return phase.cos().sum(-2), phase.sin().sum(-2)


class _RecomputeMoments(torch.autograd.Function):
    """Keep only [*, N] projections and [K] frequencies across backward."""

    @staticmethod
    def forward(ctx, values, frequencies, cuda):
        ctx.cuda_kernel = cuda
        ctx.save_for_backward(values, frequencies)
        if not cuda:
            return _eager(values, frequencies)

        shape = (*values.shape[:-1], frequencies.numel())
        real = values.new_empty(shape)
        imaginary = torch.empty_like(real)
        # A warp reduces one output. No workspace or atomic accumulation.
        launch("sigreg_moments", values, (real.numel() + 7) // 8, 256,
               values, frequencies, real, imaginary, real.numel(), values.size(-1), frequencies.numel())
        return real, imaginary

    @staticmethod
    def backward(ctx, grad_real, grad_imaginary):
        values, frequencies = ctx.saved_tensors
        if ctx.cuda_kernel and not torch.is_grad_enabled():
            result = torch.empty_like(values)
            launch("sigreg_vjp", values, (result.numel() + 255) // 256, 256,
                   values, frequencies, grad_real.contiguous(), grad_imaginary.contiguous(),
                   result, result.numel(), values.size(-1), frequencies.numel())
        else:
            # create_graph=True needs a differentiable VJP, including on CUDA.
            # The outer projection and its direction normalization stay in PyTorch.
            phase = values.unsqueeze(-1) * frequencies
            derivative = grad_imaginary.unsqueeze(-2) * phase.cos() - grad_real.unsqueeze(-2) * phase.sin()
            result = (frequencies * derivative).sum(-1)
        return result, None, None


def characteristic_sums(
    values: Tensor, frequencies: Tensor, *, backend: str = "torch",
) -> tuple[Tensor, Tensor]:
    """Sum cos(t * y) and sin(t * y) across the last axis.

    Args:
        values: Real projections of shape [..., samples], FP32 or FP64.
        frequencies: Fixed, nonempty [knots] vector of the same dtype and
            device. Trainable frequency grids are outside this contract.
        backend: "torch" records the phase operations, "recompute" recreates
            them in the VJP, and "cuda" uses FP32 NVIDIA kernels. The latter
            expects a working NVRTC installation and uses the current stream.

    Returns:
        Two tensors of shape [..., knots]. The batch is never normalized here.
        Higher derivatives use ordinary PyTorch operations on all backends.
    """
    if values.ndim < 1 or not values.numel() or values.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected a nonempty FP32 or FP64 projection with a sample axis")
    if (frequencies.ndim != 1 or not frequencies.numel() or frequencies.requires_grad
            or frequencies.dtype != values.dtype or frequencies.device != values.device):
        raise ValueError("Expected fixed frequencies matching the projection dtype and device")
    if backend == "torch":
        return _eager(values, frequencies)
    if backend == "recompute":
        return _RecomputeMoments.apply(values, frequencies, False)
    if backend != "cuda":
        raise ValueError("Unknown characteristic function backend")
    if not values.is_cuda or values.dtype != torch.float32 or torch.version.hip:
        raise ValueError("The cuda backend requires NVIDIA CUDA and FP32 projections")
    rows = values.numel() // values.size(-1)
    if max(values.numel(), rows * frequencies.numel()) >= 2**31:
        raise ValueError("Use fewer projections per tile for 32-bit CUDA indexing")
    return _RecomputeMoments.apply(values.contiguous(), frequencies.contiguous(), True)
