"""Geometry and regularization for CoAI's absolute-position GPT decoder."""

from dataclasses import dataclass

from ...configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class GPT2Config(PretrainedConfig):
    """Describe a pre-normalized decoder with a finite learned position table."""

    model_type = "coai_gpt2"

    vocab_size: int
    dim: int = 256
    layers: int = 4
    heads: int = 8
    hidden_dim: int = 1024
    max_positions: int = 1024
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.dim, self.heads, self.layers, self.hidden_dim, self.max_positions) < 1:
            raise ValueError("All GPT dimensions must be positive")
        if self.dim % self.heads or not 0 <= self.dropout < 1 or not self.norm_eps > 0:
            raise ValueError("Invalid head geometry, dropout or normalization epsilon")
