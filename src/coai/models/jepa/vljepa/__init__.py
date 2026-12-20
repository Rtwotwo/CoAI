"""VL-JEPA

Retrieve text embeddings from image or video features and detect changes across frames.

Reference: https://arxiv.org/abs/2512.10942
"""

from .configuration_vljepa import VLJEPAConfig
from .modeling_vljepa import (
    VLJEPAModel,
    VLJEPAForPreTraining,
    AlignmentOutput,
    select_changes,
)

__all__ = [
    "VLJEPAConfig",
    "VLJEPAModel",
    "VLJEPAForPreTraining",
    "AlignmentOutput",
    "select_changes",
]
