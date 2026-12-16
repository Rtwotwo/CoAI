"""Architecture of an attention-free Mamba-2 language model."""
# Mamba-2 reference: https://arxiv.org/abs/2405.21060

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class Mamba2Config(PretrainedConfig):
    """A stack of gated SSD blocks without separate feed-forward sublayers."""

    model_type = "coai_mamba2"

    vocab_size: int
    dim: int = 256
    layers: int = 6
    heads: int = 8
    expansion: int = 2
    state_dim: int = 32
    groups: int = 2
    kernel_size: int = 4
    chunk_size: int = 32
    tie_embeddings: bool = True

    def __post_init__(self):
        sizes = (self.vocab_size, self.dim, self.layers, self.heads, self.expansion,
                 self.state_dim, self.groups, self.kernel_size, self.chunk_size)
        if any(type(x) is not int or x < 1 for x in sizes):
            raise ValueError("Expected positive dimensions and sequence tile size")
        if self.dim * self.expansion % self.heads or self.heads % self.groups:
            raise ValueError("Incompatible head and coefficient geometry")
