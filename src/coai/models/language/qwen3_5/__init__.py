"""Qwen3.5 Text

Combine Gated DeltaNet with gated full attention and a dense SwiGLU block.

Reference: https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
"""

from .configuration_qwen3_5 import Qwen3_5TextConfig
from .modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextModel

__all__ = ["Qwen3_5TextConfig", "Qwen3_5TextModel", "Qwen3_5ForCausalLM"]
