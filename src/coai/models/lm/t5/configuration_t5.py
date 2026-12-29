"""Shared vocabulary and independent source and target stack sizes."""
# T5 reference: https://arxiv.org/abs/1910.10683

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class T5Config(PretrainedConfig):
    """Configure a text-to-text Transformer with shared relative position tables."""

    model_type = "coai_t5"

    vocab_size: int
    dim: int = 256
    heads: int = 8
    hidden_dim: int = 1024
    encoder_layers: int = 4
    decoder_layers: int = 4
    relative_buckets: int = 32
    max_distance: int = 128
    dropout: float = 0.1
    pad_token_id: int = 0
    decoder_start_token_id: int = 0
    eos_token_id: int | None = 1

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.dim, self.heads, self.hidden_dim, self.encoder_layers,
               self.decoder_layers) < 1 or self.dim % self.heads:
            raise ValueError("Invalid text-to-text stack dimensions")
        if self.relative_buckets < 4 or self.relative_buckets % 2 or self.max_distance <= self.relative_buckets // 2:
            raise ValueError("Use an even bucket count and a nonempty logarithmic range")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must lie in [0, 1)")
        special = (self.pad_token_id, self.decoder_start_token_id)
        if self.eos_token_id is not None:
            special += (self.eos_token_id,)
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in special):
            raise ValueError("Special token lies outside the vocabulary")
