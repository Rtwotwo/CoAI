"""Compatibility exports for coai.nn.attn.advanced."""

from .attn.advanced import DifferentialAttention, NativeSparseAttention

__all__ = [
    "DifferentialAttention", "NativeSparseAttention",
]
