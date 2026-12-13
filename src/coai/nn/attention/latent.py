"""Low-rank KV attention with optional decoupled rotary coordinates."""
# MLA reference: https://arxiv.org/abs/2405.04434

import torch
from torch import Tensor, nn
from ..cache import LayerCache
from ..functional import attend
from ..layers import RMSNorm, RotaryEmbedding, YaRN


class LatentAttention(nn.Module):
    """Multi-head latent attention with absorbed, compact inference state.

    All heads share a normalized KV latent and one positional key. A zero
    rotary width selects NoPE, useful alongside recurrent token mixers.
    """

    def __init__(self, dim: int, heads: int, rank: int, rotary_dim: int,
                 base: float = 10000.0, scale: float = 1.0, yarn: YaRN | None = None):
        super().__init__()
        if heads < 1 or dim % heads or rank < 1 or rotary_dim < 0:
            raise ValueError("Invalid latent attention dimensions")
        self.heads, self.width, self.rank = heads, dim // heads, rank
        self.rope = RotaryEmbedding(rotary_dim, base, scale, yarn) if rotary_dim else None
        self.query = nn.Linear(dim, dim + heads * rotary_dim, bias=False)
        self.down = nn.Linear(dim, rank + rotary_dim, bias=False)
        self.norm = RMSNorm(rank)
        self.up = nn.Linear(rank, 2 * dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Expand KV for training; project queries into latent space for decoding."""
        packed = self.down(inputs)
        latent = self.norm(packed[..., :self.rank])
        query = self.query(inputs).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        if cache is not None:
            return self._absorbed(query, latent, packed[..., self.rank:], cache)
        key, value = self.up(latent).unflatten(-1, (self.heads, 2 * self.width)).chunk(2, -1)
        key = key.transpose(1, 2)
        if self.rope is not None:
            position = self.rope(packed[..., self.rank:]).unsqueeze(1)
            key = torch.cat((key, position.expand(-1, self.heads, -1, -1)), -1)
            query = torch.cat((query[..., :self.width], self.rope(query[..., self.width:])), -1)
        mixed = attend(query, key, value.transpose(1, 2), causal=True)
        return self.output(mixed.transpose(1, 2).flatten(2))

    def _absorbed(self, query: Tensor, latent: Tensor, position: Tensor, cache: LayerCache) -> Tensor:
        """Move key projection before QK and value projection after probability mixing.

        The scale must reflect the original head width, not the latent rank.
        Only one normalized latent and one rotary vector are stored per token.
        """
        projections = self.up.weight.view(self.heads, 2, self.width, self.rank)
        keys, values = projections.unbind(1)
        content = query[..., :self.width] @ keys
        memory = cache.append("latent", latent).unsqueeze(1)
        address = memory
        if self.rope is not None:
            encoded = self.rope(position, cache.offset)
            address = torch.cat((memory, cache.append("position", encoded).unsqueeze(1)), -1)
            rotated = self.rope(query[..., self.width:], cache.offset)
            content = torch.cat((content, rotated), -1)
        mixed = attend(content, address, memory, causal=True, scale=query.size(-1) ** -0.5)
        expanded = mixed @ values.transpose(-1, -2)
        return self.output(expanded.transpose(1, 2).flatten(2))
