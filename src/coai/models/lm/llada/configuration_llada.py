"""Masked discrete diffusion model configuration."""
# LLaDA reference: https://arxiv.org/abs/2502.09992

from dataclasses import dataclass
import math

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class LLaDAConfig(PretrainedConfig):
    """Reserve an in-vocabulary symbol for unknown tokens during diffusion."""

    model_type = "coai_llada"

    vocab_size: int
    mask_token_id: int
    dim: int = 256
    heads: int = 8
    kv_heads: int = 2
    hidden_dim: int = 768
    layers: int = 4
    rope_base: float = 10000.
    min_probability: float = 1e-3
    tie_embeddings: bool = True

    def __post_init__(self):
        sizes = (self.vocab_size, self.dim, self.heads, self.kv_heads, self.hidden_dim, self.layers)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Expected positive model dimensions")
        if self.vocab_size < 2 or type(self.mask_token_id) is not int or not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("Reserve one mask token and at least one data token")
        if self.heads % self.kv_heads or self.dim % (2 * self.heads):
            raise ValueError("Expected whole query groups and even rotary head widths")
        if not 0 < self.min_probability <= 1 or not 1 < self.rope_base < math.inf:
            raise ValueError("Invalid masking floor or position base")
