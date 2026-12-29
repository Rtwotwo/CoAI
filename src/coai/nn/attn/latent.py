"""Low-rank KV attention with optional decoupled rotary coordinates."""
# MLA reference: https://arxiv.org/abs/2405.04434

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache import LayerCache
from ..functional import attend
from ..layers import RMSNorm, RotaryEmbedding, YaRN


def _absorb_queries(query: Tensor, projection: Tensor, content_dim: int) -> tuple[Tensor, Tensor]:
    """Move the content-key map to the query, preserving shared coordinates."""
    heads = query.size(1)
    weight = projection.unflatten(0, (heads, -1))
    key, value = weight.split((content_dim, weight.size(1) - content_dim), dim=1)
    # A contraction over the content axis avoids tiling the weights over B.
    content = torch.einsum("bhqc,hcr->bhqr", query[..., :content_dim], key)
    if content_dim < query.size(-1):
        content = torch.cat((content, query[..., content_dim:]), dim=-1)
    return content, value


def absorbed_mla(
    query: Tensor,
    memory: Tensor,
    projection: Tensor,
    *,
    content_dim: int,
    visible: Tensor | None,
    scale: float | None = None,
    backend: str = "eager",
    dropout_p: float = 0.,
    output_attentions: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Read a compact multi-head latent attention cache with a bias-free up map.

    Independent implementation of the projection identities in DeepSeek-V2
    section 2.1.1 and the absorb path in the DeepSeek-V3 inference reference.
    https://arxiv.org/abs/2405.04434
    https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py

    Args:
        query: [B,H,Q,C+P] content and already rotated query coordinates.
        memory: [B,1,S,R+P] normalized latent and shared positional key.
        projection: [H*(C+V),R] rows ordered by head, then key and value.
        content_dim: Content key width C. The value width V can differ.
        visible: Boolean [B or 1,1,Q,S] visibility, including causality.
            CUDA also accepts None for an implicit right-aligned causal mask.
        scale: Score multiplier including any YaRN correction. The default
            uses the original query width, even when R differs from C.
        backend: Eager, SDPA or native CUDA. Native reads require zero
            dropout and do not materialize attention maps.
        dropout_p: Probability dropout, explicitly set to zero at inference.
        output_attentions: Return post-dropout probabilities [B,H,Q,S].

    Returns:
        Head outputs [B,H,Q,V] and optional probabilities. An all-hidden
        row contributes zero output and zero gradients. Both contractions
        preserve gradients to the prefix, queries and projection.
    """
    if query.ndim != 4 or memory.ndim != 4 or projection.ndim != 2:
        raise ValueError("Expected rank-four query and memory and a rank-two projection")
    batch, heads, steps, width = query.shape
    length, rank = memory.size(2), projection.size(1)
    if (min(batch, heads, steps, length, rank) < 1 or type(content_dim) is not int
            or not 0 < content_dim <= width or projection.size(0) % heads
            or projection.size(0) // heads <= content_dim):
        raise ValueError("Invalid MLA head dimensions or projection layout")
    if memory.shape != (batch, 1, length, rank + width - content_dim):
        raise ValueError("Expected one latent and one shared positional key per token")
    if visible is None and backend != "cuda":
        raise ValueError("Implicit causal visibility requires native CUDA")
    if visible is not None and (
        visible.dtype != torch.bool or visible.ndim != 4 or visible.size(0) not in (1, batch)
        or visible.shape[1:] != (1, steps, length)
    ):
        raise ValueError("Expected boolean visibility with shape [B or 1,1,Q,S]")
    if backend not in ("eager", "sdpa", "cuda") or not 0. <= dropout_p <= 1.:
        raise ValueError("Invalid MLA backend or dropout probability")
    scale = width ** -0.5 if scale is None else scale
    if not 0 < scale < math.inf:
        raise ValueError("Expected a positive finite attention scale")

    if backend == "cuda" and (dropout_p or output_attentions):
        raise ValueError("Native MLA requires zero dropout and disabled attention maps")
    address, values = _absorb_queries(query, projection, content_dim)
    if backend == "cuda":
        from ...ops.attn.mla import cuda_mla_read

        mixed = cuda_mla_read(address, memory, rank=rank, visible=visible, scale=scale)
        return torch.einsum("bhqr,hvr->bhqv", mixed, values), None
    # Group queries instead of expanding memory over heads. A broadcast
    # matmul can silently allocate B*H*S*R elements when B exceeds one.
    address = address.flatten(1, 2)
    latent = memory[..., :rank]
    weights = None
    if backend == "sdpa" and not output_attentions:
        # Older SDPA kernels produce NaN for an empty row. Open it only
        # inside the kernel and cut off the entire row before projection.
        active = visible.any(-1, keepdim=True)
        mask = visible | ~active
        if steps > 1:
            mask = mask.expand(-1, heads, -1, -1).reshape(mask.size(0), 1, heads * steps, length)
        mixed = F.scaled_dot_product_attention(
            address[:, None], memory, latent, attn_mask=mask, scale=scale, dropout_p=dropout_p,
        ).reshape(batch, heads, steps, rank).masked_fill(~active, 0.)
    else:
        scores = torch.bmm(address, memory[:, 0].transpose(1, 2)).view(batch, heads, steps, length)
        scores = (scores * scale).masked_fill(~visible, torch.finfo(scores.dtype).min)
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        weights = scores.softmax(-1, dtype=dtype).to(scores.dtype).masked_fill(~visible, 0.)
        weights = F.dropout(weights, p=dropout_p, training=dropout_p > 0.)
        mixed = torch.bmm(weights.flatten(1, 2), latent[:, 0]).view(batch, heads, steps, rank)
    output = torch.einsum("bhqr,hvr->bhqv", mixed, values)
    return output, weights if output_attentions else None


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
        memory = cache.append("latent", latent).unsqueeze(1)
        address = memory
        if self.rope is not None:
            encoded = self.rope(position, cache.offset)
            address = torch.cat((memory, cache.append("position", encoded).unsqueeze(1)), -1)
            rotated = self.rope(query[..., self.width:], cache.offset)
            query = torch.cat((query[..., :self.width], rotated), -1)
        content, values = _absorb_queries(query, self.up.weight, self.width)
        mixed = attend(content, address, memory, causal=True, scale=query.size(-1) ** -0.5)
        expanded = torch.einsum("bhqr,hvr->bhqv", mixed, values)
        return self.output(expanded.transpose(1, 2).flatten(2))
