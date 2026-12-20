"""V-JEPA

Predict masked video tubelets with a momentum teacher and multi-scale target masks.

Reference: https://arxiv.org/abs/2404.08471
"""

from .configuration_vjepa import VJEPAConfig
from .modeling_vjepa import (
    diffuse_target_tokens, video_fourier_positions, VideoViTStack,
    sample_multiblock_video_mask,
    ActionConditionedPredictor, ActionPrediction,
    VJEPAModel, VJEPAForPreTraining, VideoMask, VideoPrediction, sample_tube_mask,
)

__all__ = [
    "diffuse_target_tokens", "video_fourier_positions", "VideoViTStack",
    "sample_multiblock_video_mask",
    "ActionConditionedPredictor", "ActionPrediction",
    "VJEPAConfig", "VJEPAModel", "VJEPAForPreTraining", "VideoMask", "VideoPrediction", "sample_tube_mask",
]
