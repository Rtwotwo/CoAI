"""Qwen3 family entry points with strict upstream parameter names.

The implementation of shared operations lives in coai.nn.rotary_decoder.
Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3
"""

from ...nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM
from .configuration_qwen3 import Qwen3Config


class Qwen3Model(RotaryDecoderModel):
    """Dense Qwen3 with per-head QK normalization and explicit head width."""

    config_class = Qwen3Config


class Qwen3ForCausalLM(RotaryForCausalLM):
    """Qwen3 token prediction head supporting local tensor checkpoint exchange."""

    config_class = Qwen3Config
    backbone_class = Qwen3Model
