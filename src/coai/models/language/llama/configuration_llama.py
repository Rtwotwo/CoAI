"""Llama geometry for the Transformers v4.57.3 configuration schema."""
# LLaMA reference: https://arxiv.org/abs/2302.13971

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class LlamaConfig(RotaryDecoderConfig):
    """Gated Llama decoder with configurable attention and MLP bias.

    Defaults describe the upstream configuration class and may require
    substantial memory. Use explicit small dimensions for CPU experiments.
    """

    model_type = "llama"
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
