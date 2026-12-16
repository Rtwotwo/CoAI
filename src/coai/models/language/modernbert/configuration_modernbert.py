"""Encoder geometry from ModernBERT. https://arxiv.org/abs/2412.13663"""

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class ModernBertConfig(PretrainedConfig):
    """A small encoder with the full local/global attention schedule."""

    model_type = "coai_modernbert"
    vocab_size: int
    dim: int = 128
    hidden_dim: int = 192
    heads: int = 4
    layers: int = 4
    local_radius: int = 64
    global_every: int = 3
    local_base: float = 10000.0
    global_base: float = 160000.0
    eps: float = 1e-5

    def __post_init__(self):
        sizes = self.vocab_size, self.dim, self.hidden_dim, self.heads, self.layers, self.global_every
        if any(type(n) is not int or n <= 0 for n in sizes) or self.dim % (2 * self.heads):
            raise ValueError("Use positive dimensions with even head widths")
        if type(self.local_radius) is not int or self.local_radius < 0 or not 0 < self.eps < float("inf"):
            raise ValueError("Invalid local radius or normalization epsilon")
        if any(not 1 < b < float("inf") for b in (self.local_base, self.global_base)):
            raise ValueError("Invalid rotary frequency base")
