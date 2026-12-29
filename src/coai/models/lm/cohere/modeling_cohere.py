"""First-generation Cohere attention, with optional head-specific QK gains.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere/modeling_cohere.py

Both generations share the parallel residual block, immutable cache protocol
and scaled LM head. Here every attention layer has full causal history, and
rotary positions are always active, even when QK normalization is disabled.
"""

import torch
from torch import nn

from ..cohere2.modeling_cohere2 import (
    Cohere2Attention, Cohere2DecoderLayer, Cohere2ForCausalLM, Cohere2LayerNorm,
    Cohere2Model, Cohere2RotaryEmbedding,
)
from .configuration_cohere import CohereConfig


class CohereHeadNorm(Cohere2LayerNorm):
    """Normalize each head separately and retain an independent gain per channel."""

    def __init__(self, config, heads):
        nn.Module.__init__(self)
        self.eps = config.layer_norm_eps
        self.weight = nn.Parameter(torch.ones(heads, config.head_dim))


class CohereAttention(Cohere2Attention):
    """Apply head normalization before rotating adjacent pairs of channels."""

    def __init__(self, config, layer):
        super().__init__(config, layer)
        if config.use_qk_norm:
            self.q_norm = CohereHeadNorm(config, self.heads)
            self.k_norm = CohereHeadNorm(config, self.kv_heads)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def project(self, states, phases):
        query = self.q_norm(self.q_proj(states).unflatten(-1, (self.heads, self.width)))
        key = self.k_norm(self.k_proj(states).unflatten(-1, (self.kv_heads, self.width)))
        value = self.v_proj(states).unflatten(-1, (self.kv_heads, self.width))
        return (
            Cohere2RotaryEmbedding.rotate(query.transpose(1, 2), phases),
            Cohere2RotaryEmbedding.rotate(key.transpose(1, 2), phases),
            value.transpose(1, 2),
        )


class CohereDecoderLayer(Cohere2DecoderLayer):
    """Parallel residual block with first-generation attention."""

    attention_class = CohereAttention


class CohereModel(Cohere2Model):
    """Dense rotary decoder supporting embedded image tokens and text-only IDs."""

    config_class = CohereConfig
    layer_class = CohereDecoderLayer


class CohereForCausalLM(Cohere2ForCausalLM):
    """Standalone Cohere decoder with the scaled, optionally tied vocabulary head."""

    config_class = CohereConfig
    backbone_class = CohereModel
