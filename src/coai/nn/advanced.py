"""Compatibility exports for coai.nn.attention.advanced."""

from .attention.advanced import DifferentialAttention, NativeSparseAttention

__all__ = [
    "DifferentialAttention", "NativeSparseAttention",
]
