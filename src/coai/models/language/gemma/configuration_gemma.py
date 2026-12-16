"""Gemma checkpoint geometry and computation options."""
# Gemma reference: https://arxiv.org/abs/2403.08295

from dataclasses import dataclass
from typing import ClassVar

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class GemmaConfig(RotaryDecoderConfig):
    """Use the upstream geometry by default. Supply small dimensions for local tests."""

    model_type = "gemma"
    scale_embeddings: ClassVar[bool] = True
    vocab_size: int = 256000
    hidden_size: int = 3072
    intermediate_size: int = 24576
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 256
    hidden_act: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 1
