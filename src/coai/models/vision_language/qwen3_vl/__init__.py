"""Qwen3-VL

Fuse dynamic-resolution image and video features with a causal text decoder using interleaved MRoPE and DeepStack.

Reference https://arxiv.org/abs/2511.21631
"""

from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from .modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLModel, Qwen3VLOutput
from .processing_qwen3_vl import Qwen3VLProcessor, Video, patchify
from .vision import Qwen3VLVisionModel, VisualFeatures

__all__ = [
    "Qwen3VLConfig", "Qwen3VLTextConfig", "Qwen3VLVisionConfig",
    "Qwen3VLForConditionalGeneration", "Qwen3VLModel", "Qwen3VLOutput",
    "Qwen3VLProcessor", "Video", "patchify", "Qwen3VLVisionModel", "VisualFeatures",
]
