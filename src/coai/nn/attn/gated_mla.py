"""Gated latent attention for the full-attention layers of Kimi-style hybrids."""
# Kimi Linear, https://arxiv.org/abs/2510.26692

import torch
from torch import Tensor, nn

from ..cache import LayerCache
from ..functional import attend
from ..layers import RMSNorm


class GatedLatentAttention(nn.Module):
    """NoPE latent attention with a shared key slice and gated value readout.

    The extra query coordinates interact with one key shared across all
    heads. They remain present even without rotation. During training the
    explicit path expands content keys and values. Cached decoding instead
    folds the key projection into Q and delays value projection until after
    the attention read. Both paths scale by the expanded query width.
    """

    def __init__(
        self, dim: int, heads: int, rank: int, shared_dim: int, *,
        query_rank: int | None = None, eps: float = 1e-5,
    ):
        super().__init__()
        query_rank = rank if query_rank is None else query_rank
        if min(dim, heads, rank, shared_dim, query_rank) < 1 or dim % heads:
            raise ValueError("Invalid gated latent attention geometry")
        self.heads, self.width, self.rank = heads, dim // heads, rank
        self.shared_dim = shared_dim
        self.scale = (self.width + shared_dim) ** -0.5
        self.q_a_proj = nn.Linear(dim, query_rank, bias=False)
        self.q_norm = RMSNorm(query_rank, eps)
        self.q_b_proj = nn.Linear(query_rank, dim + heads * shared_dim, bias=False)
        self.kv_a_proj = nn.Linear(dim, rank + shared_dim, bias=False)
        self.kv_norm = RMSNorm(rank, eps)
        self.kv_b_proj = nn.Linear(rank, 2 * dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Read the entire visible prefix and apply a per-channel sigmoid gate."""
        query = self.q_b_proj(self.q_norm(self.q_a_proj(x)))
        query = query.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        content, shared = self.kv_a_proj(x).split((self.rank, self.shared_dim), -1)
        latent = self.kv_norm(content)
        if cache is None:
            expanded = self.kv_b_proj(latent).unflatten(-1, (self.heads, -1))
            keys, values = expanded.transpose(1, 2).chunk(2, -1)
            keys = torch.cat((keys, shared[:, None].expand(-1, self.heads, -1, -1)), -1)
            result = attend(query, keys, values, causal=True, scale=self.scale)
        else:
            k_proj, v_proj = self.kv_b_proj.weight.view(self.heads, 2, self.width, self.rank).unbind(1)
            content_q, extra_q = query.split((self.width, self.shared_dim), -1)
            address = torch.cat((content_q @ k_proj, extra_q), -1)
            history = cache.append("latent", torch.cat((latent, shared), -1))[:, None]
            read = attend(address, history, history[..., :self.rank], causal=True, scale=self.scale)
            result = read @ v_proj.transpose(-1, -2)
        return self.o_proj(result.transpose(1, 2).flatten(2) * self.g_proj(x).sigmoid())
