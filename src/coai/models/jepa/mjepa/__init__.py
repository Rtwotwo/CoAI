"""MJEPA

Learn joint audio and video embeddings through nine masked prediction objectives.

Reference: https://arxiv.org/abs/2606.25225
"""

from .configuration_mjepa import MJEPAConfig
from .modeling_mjepa import MJEPAModel, MJEPAForPreTraining, MultimodalOutput

__all__ = ["MJEPAConfig", "MJEPAModel", "MJEPAForPreTraining", "MultimodalOutput"]
