"""Qwen2 geometry for the Transformers v4.57.3 configuration schema."""
# Qwen2 reference: https://arxiv.org/abs/2407.10671

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Qwen2Config(RotaryDecoderConfig):
    """Qwen2 with biased QKV projections and optional per-layer windows.

    Defaults describe the upstream configuration class and may require
    substantial memory. Use explicit small dimensions for CPU experiments.
    """

    model_type = "qwen2"
    supports_window = True
    per_layer_window = True
    force_qkv_bias = True

    vocab_size: int = 151936
    intermediate_size: int = 22016
    num_key_value_heads: int | None = 32
    max_position_embeddings: int = 32768
    sliding_window: int | None = 4096
