"""Compatibility exports for optimizer rules now organized by family."""

from .base import Parameters, _DenseOptimizer
from .adaptive.adamw import AdamW, _adam_update
from .matrix import Muon, orthogonalize
from .sign import Lion

__all__ = [
    "Parameters", "_DenseOptimizer",
    "AdamW", "_adam_update",
    "Muon", "orthogonalize",
    "Lion",
]
