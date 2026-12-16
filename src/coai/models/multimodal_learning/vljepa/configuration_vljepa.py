"""Vision-language embedding prediction with a query-conditioned predictor."""
# VL-JEPA reference: https://arxiv.org/abs/2512.10942

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class VLJEPAConfig(PretrainedConfig):
    """Small vision and language encoders for paired image/video and text batches."""

    model_type = "coai_vljepa"
    vocab_size: int = 4096
    dim: int = 128
    channels: int = 3
    patch_size: int = 8
    tubelet_size: int = 2
    layers: int = 2
    heads: int = 4
    hidden_dim: int = 384
    embedding_dim: int = 64
    max_text_length: int = 128
    temperature: float = 0.07

    def __post_init__(self):
        sizes = (self.vocab_size, self.dim, self.channels, self.patch_size, self.tubelet_size,
                 self.layers, self.heads, self.hidden_dim, self.embedding_dim, self.max_text_length)
        if any(type(n) is not int or n < 1 for n in sizes) or self.dim % self.heads or self.dim < 6:
            raise ValueError("Invalid vision-language geometry")
        if not 0 < self.temperature < math.inf:
            raise ValueError("Expected a positive finite temperature")
