"""CUDA recurrent inference for scalar and channel-wise gated delta rules."""
# Delta recurrence reference: https://arxiv.org/abs/2412.06464

import torch
from torch import Tensor

from ..cuda.runtime import launch


def cuda_delta_scan(
    query: Tensor, key: Tensor, value: Tensor, decay: Tensor, beta: Tensor,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Read and update a matrix per head without modifying a supplied snapshot.

    Use already normalized queries and keys in [batch, time, heads, width]
    layout. Query scaling belongs to the projection layer. Decay is a
    multiplicative factor per key channel or head, beta a scalar per head.
    The result uses the value dtype. All addressing and state math uses
    FP32. To train these projections use the differentiable PyTorch path.
    """
    if query.ndim != 4 or query.shape != key.shape or not query.numel():
        raise ValueError("Expected nonempty aligned queries and keys")
    if value.shape[:-1] != query.shape[:-1] or not value.size(-1):
        raise ValueError("Value batch, time and head dimensions must match the query")
    if beta.shape != (*key.shape[:-1], 1) or decay.shape not in (key.shape, beta.shape):
        raise ValueError("Use a scalar update and either scalar or channel decay")
    batch, time, heads, width = query.shape
    channels = value.size(-1)
    shape = batch, heads, width, channels
    if not value.is_cuda:
        raise RuntimeError("CUDA delta attention requires NVIDIA tensors")
    if state is not None and (state.shape != shape or state.dtype != torch.float32):
        raise ValueError("Expected an FP32 [batch, heads, key_dim, value_dim] state")
    for x in (query, key, value, decay, beta, state):
        if x is None:
            continue
        if x.device != value.device or not x.is_floating_point():
            raise ValueError("Expected floating point inputs on the same CUDA device")
        if x.requires_grad and torch.is_grad_enabled():
            raise RuntimeError("CUDA delta attention is inference only. Use no_grad or the torch backend")
    memory = (value.new_zeros(shape, dtype=torch.float32) if state is None
              else state.clone(memory_format=torch.contiguous_format))
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    tiles = batch * heads * ((channels + 31) // 32)
    launch(
        "delta_update", value, tiles, 32,
        query.float().contiguous(), key.float().contiguous(), value.contiguous(),
        decay.float().contiguous(), beta.float().contiguous(), memory, output,
        time, heads, width, channels, decay.size(-1),
    )
    return output, memory
