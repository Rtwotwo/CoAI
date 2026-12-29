"""Explicit opt-in binding to the fused CUDA residual RMS normalization kernel."""
# RMSNorm reference: https://arxiv.org/abs/1910.07467

import math
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _extension():
    """Defer import and compilation until the caller explicitly requests CUDA."""
    from torch.utils.cpp_extension import load

    root = Path(__file__).parents[1] / "cuda"
    return load(
        name="coai_residual_rmsnorm_v1",
        sources=[str(root / "binding.cu"), str(root / "residual_rmsnorm.cu")],
        verbose=False,
    )


def residual_rms_norm(
    inputs: Tensor, residual: Tensor, weight: Tensor, eps: float = 1e-6, *, backend: str = "torch",
) -> tuple[Tensor, Tensor]:
    """Return both the residual sum and its normalized, channel-scaled version.

    The torch implementation supports autograd. CUDA is a strict FP32
    inference path: it never silently dispatches to a different backend.
    Inputs must have matching shape and the scale covers the last axis.
    """
    if inputs.ndim < 1 or not inputs.numel() or inputs.shape != residual.shape:
        raise ValueError("Expected nonempty aligned residual tensors")
    if weight.shape != (inputs.size(-1),) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid normalization parameters")
    if any(item.device != inputs.device or item.dtype != inputs.dtype for item in (residual, weight)):
        raise ValueError("All tensors must share a device and dtype")
    if not inputs.is_floating_point():
        raise TypeError("Normalization requires floating-point tensors")
    if backend == "torch":
        combined = inputs + residual
        work = combined.float() if combined.element_size() < 4 else combined
        inverse = torch.rsqrt(work.square().mean(-1, keepdim=True) + eps)
        return combined, (work * inverse * weight).to(inputs.dtype)
    if backend != "cuda":
        raise ValueError("Choose torch or cuda")
    if not inputs.is_cuda or inputs.dtype != torch.float32:
        raise RuntimeError("The custom kernel requires CUDA FP32")
    if torch.is_grad_enabled() and any(item.requires_grad for item in (inputs, residual, weight)):
        raise RuntimeError("The CUDA implementation is inference-only")
    result = _extension().launch(inputs.contiguous(), residual.contiguous(), weight.contiguous(), eps)
    return result[0], result[1]
