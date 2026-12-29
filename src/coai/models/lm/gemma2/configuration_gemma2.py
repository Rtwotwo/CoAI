"""Gemma2 checkpoint geometry and computation options."""
# Gemma 2 reference: https://arxiv.org/abs/2408.00118

from dataclasses import dataclass
import math
from typing import ClassVar

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Gemma2Config(RotaryDecoderConfig):
    """Use the upstream geometry by default. Supply small dimensions for local tests."""

    model_type = "gemma2"
    scale_embeddings: ClassVar[bool] = True
    vocab_size: int = 256000
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 1
    supports_window: ClassVar[bool] = True
    per_layer_window: ClassVar[bool] = True
    use_sliding_window: bool = True
    sliding_window: int = 4096
    query_pre_attn_scalar: float = 256
    attn_logit_softcapping: float | None = 50.
    final_logit_softcapping: float | None = 30.

    def __post_init__(self):
        for cap in (self.attn_logit_softcapping, self.final_logit_softcapping):
            if cap is not None and not 0 < cap < math.inf:
                raise ValueError("Soft caps must be positive finite values or None")
        if not 0 < self.query_pre_attn_scalar < math.inf:
            raise ValueError("Invalid attention temperature")
        if self.layer_types is None:
            kinds = tuple(
                "sliding_attention" if i % 2 == 0 and self.use_sliding_window else "full_attention"
                for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", kinds)
        super().__post_init__()
