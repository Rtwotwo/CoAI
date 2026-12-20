"""P-JEPA

Use clip-causal attention and action pooling to learn representations of procedural video.

Reference: https://arxiv.org/abs/2606.23256
"""

from .configuration_pjepa import PJEPAConfig
from .modeling_pjepa import ActionPooler, PJEPAModel, PJEPAForPreTraining, ProceduralOutput

__all__ = ["ActionPooler", "PJEPAConfig", "PJEPAModel", "PJEPAForPreTraining", "ProceduralOutput"]
