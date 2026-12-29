"""CUDA expert selection and input-weighted SwiGLU for Llama 4 decoding.

Reference for the placement of the router score
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py

This operator is unsuitable for MoEs that weight the expert output. Moving
the sigmoid through either linear projection would change the nonlinearity.
"""

import torch
from torch import Tensor

from ..cuda.runtime import launch


def cuda_routed_swiglu(tokens: Tensor, logits: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    """Evaluate one selected expert per token without a host-side dispatch loop.

    Args:
        tokens: Contiguous hidden states of shape [N, D].
        logits: Unnormalized router scores of shape [N, E].
        gate_up: Packed [E, D, 2 * H] gate and value projections.
        down: Packed [E, H, D] output projections.

    Returns:
        The routed contribution [N, D], excluding the shared expert.
        Routing ties follow torch.topk. Storage is FP32, FP16 or BF16,
        with FP32 accumulation. This is a forward-only CUDA operator.

    Raises:
        ValueError: The tensor layout, dimensions or precision disagree.
        RuntimeError: CUDA is unavailable or backward would be required.
    """
    values = (tokens, logits, gate_up, down)
    if not all(isinstance(x, Tensor) for x in values):
        raise TypeError("Expected four tensors for routed SwiGLU")
    if tokens.ndim != 2 or logits.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3:
        raise ValueError("Expected two matrices and two rank-three expert banks")
    n, dim = tokens.shape
    experts, hidden, width = down.shape
    if (min(n, dim, experts, hidden) < 1 or width != dim or logits.shape != (n, experts)
            or gate_up.shape != (experts, dim, 2 * hidden)):
        raise ValueError("Inconsistent token or expert dimensions")
    if max(n * dim, n * hidden, logits.numel(), dim + 31, hidden + 31) >= 2**31:
        raise ValueError("Activation sizes must fit in signed 32-bit indices")
    if tokens.dtype not in (torch.float32, torch.float16, torch.bfloat16) or any(
        x.dtype != tokens.dtype or x.device != tokens.device or x.layout != torch.strided
        or not x.is_contiguous() or x.is_neg() for x in values
    ):
        raise ValueError("Use contiguous, same-device tensors with a single supported floating dtype")
    if torch.is_grad_enabled() and any(x.requires_grad for x in values):
        raise RuntimeError("Use no_grad for routed inference or the eager path for training")
    if not tokens.is_cuda or torch.version.hip:
        raise RuntimeError("Routed SwiGLU requires NVIDIA CUDA")

    # Derive IDs from a validated [N, E] matrix on the active CUDA stream.
    # Accepting an unchecked index tensor would expose a raw addressing API.
    selected, indices = logits.topk(1, dim=-1)
    scores = selected.float().sigmoid().to(tokens.dtype)
    intermediate = tokens.new_empty((n, hidden))
    output = torch.empty_like(tokens)
    launch("routed_gate", tokens, n * ((hidden + 31) // 32), 256,
           gate_up, tokens, indices, scores, intermediate, experts, dim, hidden)
    launch("routed_down", tokens, n * ((dim + 31) // 32), 256,
           down, intermediate, indices, output, experts, hidden, dim)
    return output
