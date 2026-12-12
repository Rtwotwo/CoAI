"""Sparse lexical memory using deterministic causal n-gram hashing."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .cache import LayerCache
from .layers import RMSNorm


@dataclass(frozen=True)
class NGramConfig:
    """Allocate distinct lookup tables for orders two through max_order.

    Each order uses multiple hashes. Total embedding parameters equal
    (max_order - 1) * hashes * buckets * width. Token ID zero is a real
    token; a separate internal sentinel represents missing left context.
    """

    max_order: int = 3
    hashes: int = 2
    buckets: int = 4093
    width: int = 16
    seed: int = 17

    def __post_init__(self) -> None:
        if self.max_order < 2 or self.buckets < 2 or min(self.hashes, self.width) < 1:
            raise ValueError("Invalid n-gram order, table capacity or embedding width")
        if self.buckets >= 2 ** 31:
            raise ValueError("Use fewer than 2^31 buckets to keep hash products in int64")


class NGramMemory(nn.Module):
    """Token-ID lookup with context-dependent retrieval and a gated residual.

    This module hashes raw token IDs without a tokenizer-specific canonicalizer.
    Its compact cache holds exactly max_order - 1 shifted IDs and never depends
    on the size of the learned table or on the total sequence length.
    """

    def __init__(self, dim: int, config: NGramConfig):
        super().__init__()
        self.config = config
        tables = (config.max_order - 1) * config.hashes
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        multipliers = torch.randint(
            1, config.buckets, (config.max_order, config.hashes), generator=generator
        )
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("bases", torch.arange(tables) * config.buckets, persistent=False)
        self.lookup = nn.Embedding(tables * config.buckets, config.width)
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)
        self.key = nn.Linear(tables * config.width, dim, bias=False)
        self.value = nn.Linear(tables * config.width, dim, bias=False)
        nn.init.normal_(self.lookup.weight, std=0.02)

    def indices(self, tokens: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Return [batch, time, tables] addresses, ordered by length then hash."""
        if tokens.ndim != 2 or not tokens.size(1) or tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected nonempty integer token sequences")
        history = self.config.max_order - 1
        shifted = tokens.long() + 1
        if cache is not None and cache.offset:
            shifted = torch.cat((cache.previous["ngram_tail"], shifted), dim=1)
        else:
            shifted = nn.functional.pad(shifted, (history, 0))
        if cache is not None:
            cache.current["ngram_tail"] = shifted[:, -history:].clone()
        addresses = []
        code = torch.zeros_like(tokens, dtype=torch.long).unsqueeze(-1)
        for distance in range(self.config.max_order):
            start = history - distance
            ids = shifted[:, start:start + tokens.size(1)].unsqueeze(-1)
            code = (code * self.multipliers[distance] + ids).remainder(self.config.buckets)
            if distance:
                addresses.append(code)
        return torch.cat(addresses, dim=-1) + self.bases

    def forward(self, tokens: Tensor, embeddings: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Retrieve candidate features and modulate them by normalized query-key agreement."""
        if tokens.shape != embeddings.shape[:-1]:
            raise ValueError("Token IDs must align with their embedding positions")
        retrieved = self.lookup(self.indices(tokens, cache)).flatten(-2)
        key = self.key_norm(self.key(retrieved))
        query = self.query_norm(embeddings)
        agreement = (query.float() * key.float()).sum(-1, keepdim=True) * key.size(-1) ** -0.5
        gate = agreement.sigmoid().to(embeddings.dtype)
        return embeddings + gate * self.value(retrieved)
