"""Mistral family entry points with strict upstream parameter names.

The implementation of shared operations lives in coai.nn.rotary_decoder.
Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mistral
"""

from ...nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM
from .configuration_mistral import MistralConfig


class MistralModel(RotaryDecoderModel):
    """Mistral GQA with a shared sliding-window policy across layers."""

    config_class = MistralConfig


class MistralForCausalLM(RotaryForCausalLM):
    """Mistral token prediction head supporting local tensor checkpoint exchange."""

    config_class = MistralConfig
    backbone_class = MistralModel
