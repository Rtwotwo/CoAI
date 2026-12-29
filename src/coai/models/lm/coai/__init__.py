"""CoAI decoder

Mix dense, sparse, recurrent and latent attention by layer and choose how often to repeat
each block.

Reference: https://arxiv.org/abs/1706.03762
"""

from .configuration_coai import CoAIConfig, DecoderConfig, Mixer
from .modeling_coai import CausalLM, CoAIForCausalLM, CoAIModel, DecoderBlock, build_attention

__all__ = [
    "CausalLM", "CoAIConfig", "CoAIForCausalLM", "CoAIModel", "DecoderBlock",
    "DecoderConfig", "Mixer", "build_attention",
]
