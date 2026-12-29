"""GPT-3

Global attention alternates with locally banded layers in a configurable decoder.

Reference: https://arxiv.org/abs/2005.14165
"""

from .configuration_gpt3 import GPT3Config
from .modeling_gpt3 import (
    GPT3Model,
    GPT3ForCausalLM,
    GPT3Attention,
    GPT3Block,
)

__all__ = [
    "GPT3Config",
    "GPT3Model",
    "GPT3ForCausalLM",
    "GPT3Attention",
    "GPT3Block",
]
