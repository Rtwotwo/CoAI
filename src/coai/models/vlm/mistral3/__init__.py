"""Mistral3

Pixtral encodes variable-size images with 2D rotary positions and isolated
attention. Mistral Small 3.1 merges adjacent patches and interleaves the
projected cells, row delimiters and text in a causal Mistral decoder.

https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mistral3
"""

from .configuration_mistral3 import Mistral3Config, Mistral3TextConfig, Mistral3VisionConfig, PixtralVisionConfig
from .modeling_mistral3 import (
    Mistral3CausalLMOutput, Mistral3ForImageTextToText, Mistral3Model, Mistral3ModelOutput,
)
from .processing_mistral3 import Mistral3Processor
from .vision import Mistral3MultiModalProjector, Mistral3PatchMerger, PixtralVisionModel

__all__ = [
    "Mistral3Config", "Mistral3TextConfig", "Mistral3VisionConfig", "PixtralVisionConfig",
    "Mistral3Model", "Mistral3ForImageTextToText", "Mistral3ModelOutput", "Mistral3CausalLMOutput",
    "PixtralVisionModel", "Mistral3PatchMerger", "Mistral3MultiModalProjector", "Mistral3Processor",
]
