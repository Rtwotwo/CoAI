"""Qwen3 MoE

Rotary grouped-query attention with per-head QK normalization, optional dense
layers and a sparse SwiGLU expert bank with joint load balancing.

Source https://huggingface.co/Qwen/Qwen3-30B-A3B
"""

from .configuration_qwen3_moe import Qwen3MoeConfig
from .modeling_qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoeSparseMoeBlock,
)

__all__ = [
    "Qwen3MoeConfig",
    "Qwen3MoeModel",
    "Qwen3MoeForCausalLM",
    "Qwen3MoeDecoderLayer",
    "Qwen3MoeSparseMoeBlock",
]
