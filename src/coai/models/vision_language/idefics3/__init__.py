"""Idefics3

Interleave spatially merged SigLIP patch features with text in a causal Llama decoder.

https://arxiv.org/abs/2408.12637
"""

from .configuration_idefics3 import Idefics3Config, Idefics3TextConfig, Idefics3VisionConfig
from .modeling_idefics3 import Idefics3ForConditionalGeneration, Idefics3Model, Idefics3ModelOutput
from .processing_idefics3 import Idefics3Processor, Idefics3Views
from .vision import Idefics3Connector, Idefics3VisionOutput, Idefics3VisionTransformer

__all__ = [
    "Idefics3Processor", "Idefics3Views",
    "Idefics3Config", "Idefics3TextConfig", "Idefics3VisionConfig", "Idefics3Model",
    "Idefics3ForConditionalGeneration", "Idefics3ModelOutput", "Idefics3Connector",
    "Idefics3VisionTransformer", "Idefics3VisionOutput",
]
