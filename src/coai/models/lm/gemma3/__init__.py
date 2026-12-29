"""Gemma 3 text

Local and global grouped attention, separate rotary bases and image-aware masking.

https://ai.google.dev/gemma/docs/core/model_card_3
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/gemma3
"""

from .configuration_gemma3 import Gemma3TextConfig
from .modeling_gemma3 import (
    Gemma3Attention,
    Gemma3Cache,
    Gemma3DecoderLayer,
    Gemma3ForCausalLM,
    Gemma3RMSNorm,
    Gemma3TextModel,
    Gemma3TextScaledWordEmbedding,
)

__all__ = [
    "Gemma3TextConfig",
    "Gemma3TextModel",
    "Gemma3ForCausalLM",
    "Gemma3Cache",
    "Gemma3RMSNorm",
    "Gemma3Attention",
    "Gemma3DecoderLayer",
    "Gemma3TextScaledWordEmbedding",
]
