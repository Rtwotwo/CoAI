"""I-JEPA

Predict several masked image regions from one context using an exponential moving average
teacher.

Reference: https://github.com/facebookresearch/ijepa/blob/main/src/models/vision_transformer.py
"""

from .configuration_ijepa import IJepaConfig
from .modeling_ijepa import IJepaForPreTraining, IJepaModel, IJepaPredictor, ImageMask, ImagePrediction, sample_image_mask

from .modeling_ijepa import MultiBlockImageMask, sample_multiblock_image_mask

__all__ = [
    "MultiBlockImageMask", "sample_multiblock_image_mask",
    "IJepaConfig", "IJepaForPreTraining", "IJepaModel", "IJepaPredictor",
    "ImageMask", "ImagePrediction", "sample_image_mask",
]
