"""Qwen3.5 multimodal generation.

A vision encoder, hybrid text decoder and optional dense draft module.
See https://huggingface.co/Qwen/Qwen3.5-0.8B for the released architecture.
"""

from .configuration_qwen3_5_vl import Qwen3_5Config, Qwen3_5VisionConfig
from .modeling_qwen3_5_vl import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Loss,
    Qwen3_5Model,
    Qwen3_5Output,
    partial_mrope,
)
from .mtp import Qwen3_5MTP
from .processing_qwen3_5_vl import Qwen3_5Processor, Video


__all__ = [
    "Qwen3_5Config", "Qwen3_5VisionConfig", "Qwen3_5Model", "Qwen3_5ForConditionalGeneration",
    "Qwen3_5Processor", "Qwen3_5Output", "Qwen3_5Loss", "Qwen3_5MTP", "Video", "partial_mrope",
]
