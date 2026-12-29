"""Learned absolute positions and post-normalized blocks of the original GPT."""
# GPT reference: https://github.com/openai/finetune-transformer-lm

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class GPT1Config(PretrainedConfig):
    """Use small default dimensions and opt into the published scale explicitly."""

    model_type = "coai_gpt1"
    vocab_size: int
    dim: int = 256
    heads: int = 4
    layers: int = 4
    hidden_dim: int = 1024
    max_positions: int = 512
    dropout: float = 0.1
    attention_dropout: float = 0.1
    norm_eps: float = 1e-5

    def __post_init__(self):
        sizes = (self.vocab_size, self.dim, self.heads, self.layers, self.hidden_dim, self.max_positions)
        if any(type(v) is not int or v < 1 for v in sizes) or self.dim % self.heads:
            raise ValueError("Expected positive dimensions and complete heads")
        if not (0 <= self.dropout < 1 and 0 <= self.attention_dropout < 1 and 0 < self.norm_eps < float("inf")):
            raise ValueError("Invalid dropout or normalization epsilon")

    @classmethod
    def original(cls):
        """Return the released OpenAI GPT geometry without allocating parameters."""
        return cls(40478, dim=768, heads=12, layers=12, hidden_dim=3072)
