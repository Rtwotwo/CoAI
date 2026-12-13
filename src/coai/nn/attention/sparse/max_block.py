"""Compatibility name for the MiniMax block indexer and shared-KV reader."""

from .msa2 import MiniMaxSparseAttention2 as MaxBlockAttention

__all__ = ["MaxBlockAttention"]
