"""Loss functions shared by model heads and independent training loops."""

from .linear import LinearCrossEntropyLoss, linear_cross_entropy
from .routing import router_load_balancing_loss
from .sigreg import sigreg, sigreg_batches

__all__ = ["LinearCrossEntropyLoss", "linear_cross_entropy", "router_load_balancing_loss",
           "sigreg", "sigreg_batches"]
