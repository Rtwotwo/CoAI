"""Token, segment and classification dimensions for bidirectional text encoders."""
# BERT reference: https://arxiv.org/abs/1810.04805

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class BertConfig(PretrainedConfig):
    """Set the vocabulary, segment space and post-normalized encoder geometry."""

    model_type = "coai_bert"

    vocab_size: int
    dim: int = 256
    layers: int = 4
    heads: int = 8
    hidden_dim: int = 1024
    max_positions: int = 512
    type_vocab_size: int = 2
    num_labels: int = 2
    dropout: float = 0.1
    norm_eps: float = 1e-12

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.dim, self.layers, self.heads, self.hidden_dim,
               self.max_positions, self.type_vocab_size, self.num_labels) < 1:
            raise ValueError("BERT dimensions must be positive")
        if self.dim % self.heads or not 0 <= self.dropout < 1 or not self.norm_eps > 0:
            raise ValueError("Invalid attention geometry, dropout or normalization epsilon")
