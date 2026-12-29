"""Qwen3 geometry for the Transformers v4.57.3 configuration schema."""
# Qwen3 reference: https://arxiv.org/abs/2505.09388

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Qwen3Config(RotaryDecoderConfig):
    """Dense Qwen3 with per-head QK normalization and explicit head width.

    Defaults describe the upstream configuration class and may require
    substantial memory. Use explicit small dimensions for CPU experiments.
    """

    model_type = "qwen3"
    supports_window = True
    per_layer_window = True
    normalize_qk = True

    vocab_size: int = 151936
    intermediate_size: int = 22016
    num_key_value_heads: int | None = 32
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    sliding_window: int | None = 4096
