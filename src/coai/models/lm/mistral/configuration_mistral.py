"""Mistral geometry for the Transformers v4.57.3 configuration schema."""
# Mistral 7B reference: https://arxiv.org/abs/2310.06825

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class MistralConfig(RotaryDecoderConfig):
    """Mistral GQA with a shared sliding-window policy across layers.

    Defaults describe the upstream configuration class and may require
    substantial memory. Use explicit small dimensions for CPU experiments.
    """

    model_type = "mistral"
    supports_window = True

    intermediate_size: int = 14336
    num_key_value_heads: int | None = 8
    max_position_embeddings: int = 131072
    sliding_window: int | None = 4096
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
