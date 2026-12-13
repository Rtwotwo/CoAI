"""Qwen2 family entry points with strict upstream parameter names.

The implementation of shared operations lives in coai.nn.rotary_decoder.
Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen2
"""

from ...nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM
from .configuration_qwen2 import Qwen2Config


class Qwen2Model(RotaryDecoderModel):
    """Qwen2 with biased QKV projections and optional per-layer windows."""

    config_class = Qwen2Config


class Qwen2ForCausalLM(RotaryForCausalLM):
    """Qwen2 token prediction head supporting local tensor checkpoint exchange."""

    config_class = Qwen2Config
    backbone_class = Qwen2Model
