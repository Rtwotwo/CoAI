"""Mixtral family entry points with strict upstream parameter names.

The implementation of shared operations lives in coai.nn.rotary_decoder.
Reference: https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mixtral
"""

from ...nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM
from .configuration_mixtral import MixtralConfig


class MixtralModel(RotaryDecoderModel):
    """Mixtral expert routing with top-k renormalization and load balancing."""

    config_class = MixtralConfig


class MixtralForCausalLM(RotaryForCausalLM):
    """Mixtral token prediction head supporting local tensor checkpoint exchange."""

    config_class = MixtralConfig
    backbone_class = MixtralModel
