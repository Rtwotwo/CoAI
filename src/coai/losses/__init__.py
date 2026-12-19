"""Loss functions shared by model heads and independent training loops."""

from .linear import LinearCrossEntropyLoss, linear_cross_entropy

__all__ = ["LinearCrossEntropyLoss", "linear_cross_entropy"]
