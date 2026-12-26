"""Ministral 3

Pixtral encodes variable-size images with isolated attention and merges
adjacent patches. A grouped-query Ministral 3 decoder combines the visual
cells and text using YaRN and position-dependent query scaling.

https://arxiv.org/abs/2601.08584
https://github.com/huggingface/transformers/tree/v5.15.1/src/transformers/models/ministral3
"""

from ..mistral3 import (
    Mistral3CausalLMOutput as Ministral3CausalLMOutput,
    Mistral3ModelOutput as Ministral3ModelOutput,
    Mistral3Processor as Ministral3Processor,
)
from .configuration_ministral3 import Ministral3Config, Ministral3TextConfig, Ministral3VisionConfig
from .modeling_ministral3 import Ministral3ForImageTextToText, Ministral3Model

__all__ = [
    "Ministral3Config", "Ministral3TextConfig", "Ministral3VisionConfig", "Ministral3Model",
    "Ministral3ForImageTextToText", "Ministral3Processor", "Ministral3ModelOutput", "Ministral3CausalLMOutput",
]
