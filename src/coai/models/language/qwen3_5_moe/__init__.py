"""Qwen3.5 MoE Text

Reuse the hybrid text stack with packed top-k experts and a gated shared expert.

Reference: https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
"""

from .configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from .modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextModel

__all__ = ["Qwen3_5MoeTextConfig", "Qwen3_5MoeTextModel", "Qwen3_5MoeForCausalLM"]
