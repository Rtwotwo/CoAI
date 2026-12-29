"""Kimi Delta Attention with channel-wise forgetting and low-rank time steps."""
# Kimi Delta Attention reference: https://arxiv.org/abs/2510.26692
# K3 gate settings: https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json
# Bounded decay: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/gate.py

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from ...layers import RMSNorm
from .delta_common import CausalChannelFilter, mix_delta
from .delta_rule import validate_chunk_batch


class KimiDeltaAttention(nn.Module):
    """Learn a retention factor for every key coordinate of every head.

    The Kimi Linear variant uses unbounded negative log decay and a
    factorized output gate. K3 selects bounded log decay and projects the
    output gate directly from the residual stream. The forget projection
    remains low rank in both variants. This is a floating-point reference.
    """

    def __init__(
        self, dim: int, heads: int, *, head_dim: int | None = None,
        rank: int | None = None, kernel_size: int = 4, chunk_size: int = 32,
        lower_bound: float | None = None, full_rank_gate: bool = False, eps: float = 1e-5,
        backend: str = "torch", chunks_per_batch: int | None = None,
    ):
        super().__init__()
        if min(dim, heads) < 1 or chunk_size < 0 or (head_dim is None and dim % heads):
            raise ValueError("Invalid KDA dimensions or chunk length")
        if lower_bound is not None and not -math.inf < lower_bound < 0:
            raise ValueError("Bounded log decay needs a finite negative lower bound")
        self.head_dim = dim // heads if head_dim is None else head_dim
        rank = self.head_dim if rank is None else rank
        if min(self.head_dim, rank) <= 0:
            raise ValueError("Expected positive head and gate widths")
        self.heads = heads
        validate_chunk_batch(chunks_per_batch)
        self.chunk_size = chunk_size
        self.chunks_per_batch = chunks_per_batch
        if backend not in ("torch", "cuda"):
            raise ValueError("Expected torch or cuda for the delta backend")
        self.backend = backend
        self.lower_bound = lower_bound
        width = heads * self.head_dim
        self.q_proj = nn.Linear(dim, width, bias=False)
        self.k_proj = nn.Linear(dim, width, bias=False)
        self.v_proj = nn.Linear(dim, width, bias=False)
        self.q_conv1d = CausalChannelFilter(width, kernel_size)
        self.k_conv1d = CausalChannelFilter(width, kernel_size)
        self.v_conv1d = CausalChannelFilter(width, kernel_size)
        self.f_a_proj = nn.Linear(dim, rank, bias=False)
        self.f_b_proj = nn.Linear(rank, width, bias=False)
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(1.0, 16.0).log())
        self.dt_bias = nn.Parameter(torch.full((width,), -3.0))
        self.b_proj = nn.Linear(dim, heads, bias=False)
        self.g_a_proj = nn.Identity() if full_rank_gate else nn.Linear(dim, rank, bias=False)
        self.g_b_proj = nn.Linear(dim if full_rank_gate else rank, width, bias=False)
        self.o_norm = RMSNorm(self.head_dim, eps=eps)
        self.o_proj = nn.Linear(width, dim, bias=False)

    def log_retention(self, inputs: Tensor) -> Tensor:
        """Compute the safe gate in log space before exponentiating in FP32."""
        step = self.f_b_proj(self.f_a_proj(inputs)).float() + self.dt_bias.float()
        step = step.unflatten(-1, (self.heads, self.head_dim))
        rates = self.A_log.float().exp()[:, None]
        if self.lower_bound is None:
            return -rates * F.softplus(step)
        return self.lower_bound * (rates * step).sigmoid()

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Update the filtered history and matrix state without modifying the prefix."""
        shape = self.heads, self.head_dim
        q = self.q_conv1d(self.q_proj(inputs), cache, "query_tail").unflatten(-1, shape)
        k = self.k_conv1d(self.k_proj(inputs), cache, "key_tail").unflatten(-1, shape)
        v = self.v_conv1d(self.v_proj(inputs), cache, "value_tail").unflatten(-1, shape)
        result = mix_delta(
            q, k, v, self.log_retention(inputs), self.b_proj(inputs), cache, self.chunk_size,
            self.backend, chunks_per_batch=self.chunks_per_batch,
        )
        gate = self.g_b_proj(self.g_a_proj(inputs)).float().sigmoid()
        return self.o_proj((self.o_norm(result.float()).flatten(2) * gate).to(inputs.dtype))
