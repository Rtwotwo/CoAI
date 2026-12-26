"""Small Moshi geometry for text and two streams of discrete speech codes.

https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/loaders.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/moshi/configuration_moshi.py
"""

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class MoshiConfig(PretrainedConfig):
    """Each speaker uses the same codebook delays, with undelayed text."""

    model_type = "moshi"
    vocab_size: int = 128
    audio_vocab_size: int = 32
    num_codebooks: int = 4
    codebook_delays: tuple[int, ...] | None = None

    hidden_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int | None = None
    ffn_dim: int = 192
    sliding_window: int | None = 128
    rope_theta: float = 10000.0

    depth_hidden_size: int = 32
    depth_num_hidden_layers: int = 2
    depth_num_attention_heads: int = 4
    depth_num_key_value_heads: int | None = None
    depth_ffn_dim: int = 96
    rms_norm_eps: float = 1e-8
    initializer_range: float = 0.02

    def __post_init__(self):
        sizes = [self.vocab_size, self.audio_vocab_size, self.num_codebooks]
        if self.sliding_window is not None:
            sizes.append(self.sliding_window)
        for prefix in ("", "depth_"):
            heads = getattr(self, prefix + "num_attention_heads")
            kv_name = prefix + "num_key_value_heads"
            if getattr(self, kv_name) is None:
                object.__setattr__(self, kv_name, heads)
            sizes.extend(getattr(self, prefix + key) for key in (
                "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "ffn_dim",
            ))
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Moshi dimensions and window must be positive integers")
        if self.hidden_size % (2 * self.num_attention_heads):
            raise ValueError("Temporal heads must divide hidden_size with even rotary width")
        if self.depth_hidden_size % self.depth_num_attention_heads:
            raise ValueError("Depth heads must divide depth_hidden_size")
        if self.num_attention_heads % self.num_key_value_heads or (
            self.depth_num_attention_heads % self.depth_num_key_value_heads
        ):
            raise ValueError("Key/value heads must divide query heads")
        if self.ffn_dim % 2 or self.depth_ffn_dim % 2:
            raise ValueError("Each gated ffn_dim must be even")
        if not all(0 < v < math.inf for v in (self.rope_theta, self.rms_norm_eps, self.initializer_range)):
            raise ValueError("Expected positive finite rotary, normalization and initialization scales")

        delays = self.codebook_delays
        if delays is None:
            delays = (0,) + (1,) * (self.num_codebooks - 1)
        if len(delays) != self.num_codebooks or any(type(d) is not int or d < 0 for d in delays):
            raise ValueError("Expected one nonnegative delay per codebook")
        object.__setattr__(self, "codebook_delays", tuple(delays))
