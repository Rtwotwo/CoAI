"""Llama family entry points with strict upstream parameter names.

The implementation of shared operations lives in coai.nn.rotary_decoder.
Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama
"""

from ...nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM
from .configuration_llama import LlamaConfig


class LlamaModel(RotaryDecoderModel):
    """Gated Llama decoder with configurable attention and MLP bias."""

    config_class = LlamaConfig


class LlamaForCausalLM(RotaryForCausalLM):
    """Llama token prediction head supporting local tensor checkpoint exchange."""

    config_class = LlamaConfig
    backbone_class = LlamaModel
