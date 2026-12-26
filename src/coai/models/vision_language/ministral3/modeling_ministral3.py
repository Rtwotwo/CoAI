"""Ministral 3 attention on the native Mistral3 image-text and branch paths.

https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/modeling_rope_utils.py
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/mistral3/modeling_mistral3.py
https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/params.json
"""

import math

import torch
from torch import nn

from ....checkpoint_utils import save_weights
from ...language.mistral.modeling_mistral import MistralAttention, MistralDecoderLayer, MistralMLP, MistralRMSNorm
from ..mistral3.modeling_mistral3 import (
    Mistral3ForImageTextToText, Mistral3Model, _Decoder, _Mistral3PreTrainedModel,
)
from ..mistral3.vision import Mistral3MultiModalProjector, PixtralVisionModel
from .configuration_ministral3 import Ministral3Config, Ministral3TextConfig


def _yarn_frequencies(dim, rope, device=None):
    """Blend extrapolation at high frequencies with interpolation at low frequencies."""
    theta = rope["rope_theta"]
    context = rope["original_max_position_embeddings"]

    def boundary(rotations):
        return dim * math.log(context / (math.tau * rotations)) / (2 * math.log(theta))

    low, high = boundary(rope["beta_fast"]), boundary(rope["beta_slow"])
    if rope.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(0, low), min(dim - 1, high)
    indices = torch.arange(dim // 2, dtype=torch.float32, device=device)
    fine = 1 - ((indices - low) / (high - low or 0.001)).clamp(0, 1)
    periods = theta ** (2 * indices / dim)
    return (1. / (rope["factor"] * periods)) * (1 - fine) + (1. / periods) * fine


def _amplitude(rope):
    """Released mscale and mscale_all_dim cancel, leaving unit rotary amplitude."""
    if "attention_factor" in rope:
        return rope["attention_factor"]
    gain = 0.1 * math.log(rope["factor"])
    if rope["mscale"] and rope["mscale_all_dim"]:
        return (1 + gain * rope["mscale"]) / (1 + gain * rope["mscale_all_dim"])
    return 1 + gain


class Ministral3RotaryEmbedding(nn.Module):
    """Compute the shared rotary phases and one query gain per logical token."""

    def __init__(self, config: Ministral3TextConfig):
        super().__init__()
        self.dim = config.head_dim
        self.rope = dict(config.rope_parameters)
        self.attention_scaling = _amplitude(self.rope)
        self.register_buffer("inv_freq", _yarn_frequencies(self.dim, self.rope), persistent=False)

    def forward(self, positions, dtype):
        # Recompute from the original constants if Module.to cast the buffer.
        # Rounding a frequency to BF16 before a 256K rotation loses whole cycles.
        freq = self.inv_freq
        if freq.dtype != torch.float32:
            freq = _yarn_frequencies(self.dim, self.rope, positions.device)
        coords = positions.float()
        phase = (coords[..., None] * freq).repeat(1, 1, 2).unsqueeze(1)
        cos = (phase.cos() * self.attention_scaling).to(dtype)
        sin = (phase.sin() * self.attention_scaling).to(dtype)
        # The v5.15.1 attention implementation uses per-row position_ids. A
        # padded batch or a shared branch can straddle different 16K intervals.
        intervals = torch.floor(coords / self.rope["original_max_position_embeddings"])
        gain = 1 + self.rope["llama_4_scaling_beta"] * torch.log(1 + intervals)
        return cos, sin, gain[:, None, :, None].to(dtype)


class _Ministral3Attention(MistralAttention):
    def project(self, states, phases):
        """Scale rotated Q only, including when branches call project directly."""
        q, k, v = super().project(states, phases[:2])
        return q * phases[2], k, v


class _Ministral3Layer(MistralDecoderLayer):
    def __init__(self, config, index):
        nn.Module.__init__(self)
        self.self_attn = _Ministral3Attention(config, index)
        self.input_layernorm = MistralRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MistralRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MistralMLP(config)


class _Ministral3Decoder(_Decoder):
    config_class = Ministral3TextConfig
    layer_class = _Ministral3Layer
    rotary_class = Ministral3RotaryEmbedding


class _Ministral3Checkpoint:
    config_class = Ministral3Config

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        """Distinguish the native task name from Transformers' Mistral3 container."""
        metadata = self.config.to_transformers_dict()
        if not self.has_lm_head:
            metadata["architectures"] = ["Mistral3Model"]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class Ministral3Model(_Ministral3Checkpoint, Mistral3Model):
    """Fuse the inherited Pixtral projections into a full-attention Ministral 3 decoder."""

    def __init__(self, config: Ministral3Config):
        _Mistral3PreTrainedModel.__init__(self, config)
        self.vision_tower = PixtralVisionModel(
            config.vision_config, attention_backend=config.attention_backend,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.multi_modal_projector = Mistral3MultiModalProjector(config)
        self.language_model = _Ministral3Decoder(config.text_config)

    def _inspect(self, input_ids, *, position_ids=None, **inputs):
        if position_ids is not None and (position_ids < 0).any():
            raise ValueError("Ministral 3 requires nonnegative positions for logarithmic query scaling")
        return super()._inspect(input_ids, position_ids=position_ids, **inputs)


class Ministral3ForImageTextToText(_Ministral3Checkpoint, Mistral3ForImageTextToText):
    """Answer training, prefix reuse and branch decoding with released weight sharing."""

    def __init__(self, config: Ministral3Config):
        _Mistral3PreTrainedModel.__init__(self, config)
        self.model = Ministral3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)
