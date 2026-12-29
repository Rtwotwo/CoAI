"""InternVL

Encode dynamic image tiles and thumbnails with InternVision, then use pixel
unshuffle and an MLP to insert visual features into a Llama or Qwen2 decoder.

https://github.com/OpenGVLab/InternVL
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/internvl
https://huggingface.co/OpenGVLab/InternVL3-1B-hf
"""

from .configuration_internvl import InternVLConfig, InternVLVisionConfig
from .modeling_internvl import InternVLForConditionalGeneration, InternVLModel
from .processing_internvl import InternVLProcessor
from .vision import InternVLMultiModalProjector, InternVLVisionModel

__all__ = [
    "InternVLConfig", "InternVLModel", "InternVLForConditionalGeneration", "InternVLProcessor",
    "InternVLVisionConfig", "InternVLVisionModel", "InternVLMultiModalProjector",
]
