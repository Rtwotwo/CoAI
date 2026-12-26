"""Qwen3.5 MoE multimodal generation.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B
"""

from ..qwen3_5_vl.modeling_qwen3_5_vl import partial_mrope
from .configuration_qwen3_5_moe_vl import Qwen3_5MoeConfig, Qwen3_5MoeVisionConfig
from .modeling_qwen3_5_moe_vl import (
    Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeLoss, Qwen3_5MoeModel, Qwen3_5MoeOutput,
)
from .mtp import Qwen3_5MoeMTP
from .processing_qwen3_5_moe_vl import Qwen3_5MoeProcessor, Video


__all__ = [
    "Qwen3_5MoeConfig", "Qwen3_5MoeVisionConfig", "Qwen3_5MoeModel", "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoeProcessor", "Qwen3_5MoeOutput", "Qwen3_5MoeLoss", "Qwen3_5MoeMTP", "Video", "partial_mrope",
]
