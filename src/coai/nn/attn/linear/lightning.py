"""MiniMax-Text-01 style Lightning Attention with geometric head decay."""
# Lightning reference: https://arxiv.org/abs/2501.08313

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from ...layers import RMSNorm
from .delta_common import recurrent_state


def lightning_attention(
    query: Tensor, key: Tensor, value: Tensor, slopes: Tensor,
    state: Tensor | None = None, *, block_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Compute causal, exponentially discounted dot products without softmax.

    All streams have shape [batch, time, heads, channels]. A fully expanded
    kernel entry is exp(-slope[h] * (i - j)) times the dot product for j <= i.
    The incoming memory is the outer-product sum through the previous token,
    so the first row of a new block discounts it exactly once. Return FP32
    memory for subsequent calls, including the final incomplete block.
    """
    if query.shape != key.shape or query.ndim != 4 or min(query.shape) < 1:
        raise ValueError("Expected aligned queries and keys with four nonempty axes")
    if value.shape[:-1] != query.shape[:-1] or block_size <= 0 or not value.size(-1):
        raise ValueError("Invalid value shape or block length")
    batch, length, heads, width = query.shape
    if slopes.shape != (heads,) or (slopes < 0).any() or not slopes.isfinite().all():
        raise ValueError("Supply one finite nonnegative decay rate per head")
    shape = batch, heads, width, value.size(-1)
    if state is None:
        state = query.new_zeros(shape, dtype=torch.float32)
    if state.shape != shape:
        raise ValueError("Incompatible Lightning memory shape")
    for x in (query, key, value, slopes, state):
        if not x.is_floating_point() or x.device != query.device:
            raise ValueError("Use floating tensors on the query device")
    parts = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        rate = slopes.float()[:, None, None]
        memory = state.float()
        for start in range(0, length, block_size):
            q, k, v = (x[:, start:start + block_size].transpose(1, 2).float()
                       for x in (query, key, value))
            count = q.size(2)
            positions = torch.arange(1, count + 1, device=q.device, dtype=torch.float32)
            age = positions[:, None] - positions[None, :]
            # Mask before exp so future distances cannot overflow and poison gradients.
            diagonal = (-rate * age).masked_fill(age < 0, -torch.inf).exp()
            past = (-rate * positions[:, None]).exp()
            carry = (-rate * (count - positions[:, None])).exp()
            local = ((q @ k.transpose(-1, -2)) * diagonal) @ v
            parts.append(local + (q * past) @ memory)
            memory = (-rate * count).exp() * memory + (k * carry).transpose(-1, -2) @ v
    return torch.cat(parts, 2).transpose(1, 2).to(query.dtype), memory


class MiniMaxLightningAttention(nn.Module):
    """Depth-scaled per-head decay, packed SiLU projections and gated RMS readout.

    This layer belongs to the MiniMax-01 hybrid stack. MiniMax-M4's MSA2
    uses token blocks with a learned index and has a different cache contract.
    """

    def __init__(
        self, dim: int, heads: int, *, layer_index: int = 0, layers: int = 1,
        block_size: int = 64, eps: float = 1e-5,
    ):
        super().__init__()
        if min(dim, heads, block_size) < 1 or dim % heads or not 0 <= layer_index < layers:
            raise ValueError("Invalid Lightning layer geometry or depth")
        self.heads = heads
        self.block_size = block_size
        self.depth_factor = 1.0 - layer_index / (layers - 1 + 1e-5) + 1e-5
        self.register_buffer("head_numbers", torch.arange(1, heads + 1), persistent=False)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.norm = RMSNorm(dim, eps)
        self.output_gate = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    @property
    def slopes(self) -> Tensor:
        """Keep geometric decay in FP32 when parameters use reduced precision."""
        return torch.exp2(self.head_numbers.float() * (-8.0 / self.heads)) * self.depth_factor

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Run a prefill or append a suffix using only a fixed-size matrix."""
        packed = F.silu(self.qkv_proj(inputs)).unflatten(-1, (self.heads, -1))
        q, k, v = packed.chunk(3, dim=-1)
        out, state = lightning_attention(
            q, k, v, self.slopes, recurrent_state(cache), block_size=self.block_size,
        )
        if cache is not None:
            cache.current["memory"] = state
        hidden = self.norm(out.flatten(2)) * self.output_gate(inputs).sigmoid()
        return self.out_proj(hidden)
