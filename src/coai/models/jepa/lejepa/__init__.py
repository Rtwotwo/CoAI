"""LeJEPA

Align multiple views with a shared encoder and sliced Gaussian regularization.

Reference: https://arxiv.org/abs/2511.08544
"""

from .configuration_lejepa import LeJEPAConfig
from .modeling_lejepa import (
    LeJEPAModel,
    LeJEPAForPreTraining,
    ViewPrediction,
    sigreg,
    sigreg_batches,
)

__all__ = [
    "LeJEPAConfig",
    "LeJEPAModel",
    "LeJEPAForPreTraining",
    "ViewPrediction",
    "sigreg",
    "sigreg_batches",
]
