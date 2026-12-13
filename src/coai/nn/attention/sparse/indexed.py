"""Multi-head rectified token indexing and absorbed latent attention."""
# Lightning indexer, https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from ...position import RotaryEmbedding, YaRN
from ..latent import LatentAttention
from .selection import gather_units


def index_kl(scores: Tensor, target: Tensor) -> Tensor:
    """Match an index distribution to detached attention mass over the same units."""
    return F.kl_div(scores.float().log_softmax(-1), target.detach().float(), reduction="batchmean")


def top_indices(scores: Tensor, limit: int) -> Tensor:
    """Use a stable ordering for ties so different chunk boundaries agree."""
    return scores.argsort(dim=-1, descending=True, stable=True)[:, :limit]


class LightningIndexer(nn.Module):
    """Rank candidate vectors with a learned mixture of rectified head scores."""

    def __init__(self, dim: int, heads: int, width: int, *, key_dim: int | None = None):
        super().__init__()
        if min(dim, heads, width) < 1:
            raise ValueError("Indexer dimensions must be positive")
        self.heads = heads
        self.query = nn.Linear(dim, heads * width, bias=False)
        self.key = nn.Linear(key_dim or dim, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.weights = nn.Linear(dim, heads, bias=False)

    def project(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project the suffix once, before iterating over causal candidate sets."""
        query = self.query(inputs).unflatten(-1, (self.heads, -1))
        return query, self.norm(self.key(inputs)), self.weights(inputs)

    @staticmethod
    def score(query: Tensor, keys: Tensor, weights: Tensor) -> Tensor:
        """Return one score per candidate, aggregated across all index heads."""
        products = torch.bmm(query.float(), keys.float().transpose(1, 2))
        scaled = weights.float() * (query.size(1) * query.size(2)) ** -0.5
        return (products.relu() * scaled.unsqueeze(-1)).sum(1)


class IndexedLatentAttention(LatentAttention):
    """Top-k sparse MLA with optional reuse of another layer's integer decisions.

    Each follower owns separate latent and positional projections. Only the
    selected token IDs cross layers. The leader alone stores index keys.
    An optional training loss teaches its discrete indexer from a dense,
    detached reference over causally available keys.
    """

    def __init__(
        self, dim: int, heads: int, rank: int, rotary_dim: int, *, top_k: int,
        index_heads: int, reuse: bool = False, base: float = 10000.0,
        scale: float = 1.0, yarn: YaRN | None = None,
    ):
        super().__init__(dim, heads, rank, rotary_dim, base, scale, yarn)
        if top_k < 1 or rotary_dim < 2:
            raise ValueError("Indexed latent attention needs top-k and a positive rotary width")
        self.top_k = top_k
        self.indexer = None if reuse else LightningIndexer(dim, index_heads, self.width)
        self.index_rope = None if reuse else RotaryEmbedding(self.width, base, scale, yarn)

    def forward(
        self, inputs: Tensor, cache: LayerCache | None = None, *,
        routes: list[Tensor] | None = None, index_losses: list[Tensor] | None = None,
    ) -> Tensor:
        """Attend to selected latent rows without expanding full per-head KV tensors."""
        batch, length, _ = inputs.shape
        offset = 0 if cache is None else cache.offset
        if self.indexer is None and (routes is None or len(routes) != length):
            raise ValueError("An index follower requires a leader for this exact suffix")
        packed = self.down(inputs)
        memory = self.norm(packed[..., :self.rank])
        position = self.rope(packed[..., self.rank:], offset)
        if cache is not None:
            memory = cache.append("latent", memory)
            position = cache.append("position", position)
        key_map, value_map = self.up.weight.view(self.heads, 2, self.width, self.rank).unbind(1)
        q = self.query(inputs).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        query = torch.cat((q[..., :self.width] @ key_map, self.rope(q[..., self.width:], offset)), -1)
        address = torch.cat((memory, position), -1)
        if self.indexer is not None:
            if routes is not None:
                routes.clear()
            probes, keys, weights = self.indexer.project(inputs)
            probes = self.index_rope(probes.transpose(1, 2), offset).transpose(1, 2)
            keys = self.index_rope(keys, offset)
            if cache is not None:
                keys = cache.append("index_keys", keys)

        scale = q.size(-1) ** -0.5
        outputs = []
        for t in range(length):
            stop = offset + t + 1
            current = query[:, :, t]
            if self.indexer is None:
                indices = routes[t]
                if indices.shape != (batch, min(stop, self.top_k)) or ((indices < 0) | (indices >= stop)).any():
                    raise ValueError("An index route references unavailable tokens")
            else:
                scores = self.indexer.score(probes[:, t], keys[:, :stop], weights[:, t])
                indices = top_indices(scores, self.top_k)
                if routes is not None:
                    routes.append(indices)
                if index_losses is not None:
                    with torch.no_grad():
                        logits = (current @ address[:, :stop].transpose(1, 2)) * scale
                        teacher = logits.float().softmax(-1).mean(1)
                    index_losses.append(index_kl(scores, teacher))
            selected = gather_units(address, indices)
            logits = (current @ selected.transpose(1, 2)) * scale
            probabilities = logits.float().softmax(-1).to(memory.dtype)
            outputs.append(probabilities @ selected[..., :self.rank])
        mixed = torch.stack(outputs, dim=2) @ value_map.transpose(-1, -2)
        return self.output(mixed.transpose(1, 2).flatten(2))
