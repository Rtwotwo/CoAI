"""BD3-LM masking geometry. https://arxiv.org/abs/2503.09573"""

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class BD3LMConfig(PretrainedConfig):
    """The mask ID must be reserved exclusively for corrupted tokens."""

    model_type = "coai_bd3lm"
    vocab_size: int
    mask_token_id: int = 0
    dim: int = 128
    hidden_dim: int = 384
    heads: int = 4
    layers: int = 4
    block_size: int = 8
    max_positions: int = 1024
    tiled: bool = False

    def __post_init__(self):
        sizes = self.vocab_size, self.dim, self.hidden_dim, self.heads, self.layers, self.block_size, self.max_positions
        if any(type(n) is not int or n <= 0 for n in sizes) or self.dim % self.heads:
            raise ValueError("Invalid decoder geometry")
        if self.vocab_size < 2 or type(self.mask_token_id) is not int or not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("Reserve one mask ID and at least one data ID")
