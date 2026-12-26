"""LoopVL

Penguin visual encoding, query-conditioned visual anchors and nested HRM-Text loops with text-only generation.

Reference https://arxiv.org/abs/2609.38426
"""

from .configuration_loopvl import LoopVLConfig, LoopVLVisionConfig
from .processing_loopvl import LoopVLProcessor, LoopVLImageFeatures
from .modeling_loopvl import LoopVLModel, LoopVLForConditionalGeneration, LoopVLCache, LoopVLOutput

__all__ = [
    "LoopVLConfig", "LoopVLVisionConfig", "LoopVLProcessor", "LoopVLImageFeatures",
    "LoopVLModel", "LoopVLForConditionalGeneration", "LoopVLCache", "LoopVLOutput",
]
