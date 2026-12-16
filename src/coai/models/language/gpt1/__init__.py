"""GPT-1

Post-normalized decoder blocks support the original NumPy archive and a joint multiple-
choice objective.

Reference: https://github.com/openai/finetune-transformer-lm
"""

from .configuration_gpt1 import GPT1Config
from .modeling_gpt1 import (
    GPT1Model,
    GPT1ForCausalLM,
    GPT1DoubleHeadsModel, GPT1ChoiceOutput, pack_story_choices,
    GPT1Block,
    GPT1Attention,
)

__all__ = [
    "GPT1Config",
    "GPT1Model",
    "GPT1ForCausalLM",
    "GPT1DoubleHeadsModel", "GPT1ChoiceOutput", "pack_story_choices",
    "GPT1Block",
    "GPT1Attention",
]
