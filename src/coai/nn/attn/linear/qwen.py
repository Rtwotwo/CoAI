"""Grouped Gated DeltaNet as used in the Qwen3.5 text stack."""
# Qwen Gated DeltaNet reference: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from ...layers import RMSNorm
from .delta_common import CausalChannelFilter, mix_delta
from .delta_rule import validate_chunk_batch


class QwenGatedDeltaNet(nn.Module):
    """Combine shared addresses with independently gated value memories.

    The key head count divides the value head count. Each value head owns
    its own update rate, decay, readout gate and recurrent matrix. Repeated
    addresses use contiguous groups, matching the head order in Qwen3.5.
    The key and value dimensions do not need to coincide.

    Set chunk_size to zero for the recurrent oracle. Nonzero chunk lengths
    use the triangular solver for prefill and the same one-step rule for
    generation. The state shape is [batch, value_heads, key_dim, value_dim].
    """

    def __init__(
        self, dim: int, heads: int, *, key_heads: int | None = None,
        key_dim: int | None = None, value_dim: int | None = None,
        kernel_size: int = 4, chunk_size: int = 32, eps: float = 1e-6,
        backend: str = "torch", chunks_per_batch: int | None = None,
    ):
        super().__init__()
        key_heads = heads if key_heads is None else key_heads
        if min(dim, heads, key_heads) < 1 or heads % key_heads or chunk_size < 0:
            raise ValueError("Expected a whole number of value heads per key head")
        if (key_dim is None or value_dim is None) and dim % heads:
            raise ValueError("Specify both head widths for a nondivisible model dimension")
        self.head_k_dim = dim // heads if key_dim is None else key_dim
        self.head_v_dim = dim // heads if value_dim is None else value_dim
        if min(self.head_k_dim, self.head_v_dim) < 1:
            raise ValueError("Head widths must be positive")
        self.num_k_heads = key_heads
        self.num_v_heads = heads
        self.key_dim = key_heads * self.head_k_dim
        self.value_dim = heads * self.head_v_dim
        validate_chunk_batch(chunks_per_batch)
        self.chunk_size = chunk_size
        self.chunks_per_batch = chunks_per_batch
        if backend not in ("torch", "cuda"):
            raise ValueError("Expected torch or cuda for the delta backend")
        self.backend = backend
        width = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = nn.Linear(dim, width, bias=False)
        self.conv1d = CausalChannelFilter(width, kernel_size)
        self.in_proj_z = nn.Linear(dim, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(dim, heads, bias=False)
        self.in_proj_b = nn.Linear(dim, heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(heads))
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(0.01, 16.0).log())
        self.norm = RMSNorm(self.head_v_dim, eps=eps)
        self.out_proj = nn.Linear(self.value_dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Convolve only QKV. Time constants and output gates see the original stream."""
        qkv = self.conv1d(self.in_proj_qkv(inputs), cache, "conv")
        q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        repeats = self.num_v_heads // self.num_k_heads

        def share(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.num_k_heads, self.head_k_dim)).repeat_interleave(repeats, 2)

        values = v.unflatten(-1, (self.num_v_heads, self.head_v_dim))
        steps = F.softplus(self.in_proj_a(inputs).float() + self.dt_bias.float())
        log_decay = -self.A_log.float().exp() * steps
        mixed = mix_delta(
            share(q), share(k), values, log_decay.unsqueeze(-1),
            self.in_proj_b(inputs), cache, self.chunk_size,
            self.backend, chunks_per_batch=self.chunks_per_batch,
        )
        normalized = self.norm(mixed.float()).flatten(2)
        hidden = normalized * F.silu(self.in_proj_z(inputs).float())
        return self.out_proj(hidden.to(inputs.dtype))
