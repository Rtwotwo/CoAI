"""Compatibility imports for independent differential and sparse layers."""

from .differential import DifferentialAttention
from .sparse.native import NativeSparseAttention

__all__ = [
    "DifferentialAttention",
    "NativeSparseAttention",
]
