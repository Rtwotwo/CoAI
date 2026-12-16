"""DeepSeek-V3

Low-rank key and value projections pair with shared experts and group-limited routing.

Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/deepseek_v3
"""

from .configuration_deepseek_v3 import DeepseekV3Config
from .modeling_deepseek_v3 import (
    DeepseekV3Model,
    DeepseekV3ForCausalLM,
    DeepseekV3Attention,
    DeepseekV3DecoderLayer,
    DeepseekV3RMSNorm,
    DeepseekV3ForSequenceClassification,
    DeepseekV3ForTokenClassification,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3TopkRouter,
)

__all__ = [
    "DeepseekV3Config",
    "DeepseekV3Model",
    "DeepseekV3ForCausalLM",
    "DeepseekV3Attention",
    "DeepseekV3DecoderLayer",
    "DeepseekV3RMSNorm",
    "DeepseekV3ForSequenceClassification",
    "DeepseekV3ForTokenClassification",
    "DeepseekV3MLP",
    "DeepseekV3MoE",
    "DeepseekV3TopkRouter",
]
