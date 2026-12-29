"""Mixtral geometry for the Transformers v4.57.3 configuration schema."""
# Mixtral reference: https://arxiv.org/abs/2401.04088

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class MixtralConfig(RotaryDecoderConfig):
    """Mixtral expert routing with top-k renormalization and load balancing.

    Defaults describe the upstream configuration class and may require
    substantial memory. Use explicit small dimensions for CPU experiments.
    """

    model_type = "mixtral"
    supports_window = True
    sparse = True

    intermediate_size: int = 14336
    num_key_value_heads: int | None = 8
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.
    num_local_experts: int = 8
    num_experts_per_tok: int = 2
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    router_token_chunk_size: int | None = None
