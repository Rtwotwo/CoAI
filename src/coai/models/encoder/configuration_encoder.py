"""Shared input geometry for bidirectional encoder families."""

from dataclasses import dataclass

from ...configuration_utils import PretrainedConfig
from ...nn.activations import Activation


@dataclass(frozen=True)
class EncoderConfig(PretrainedConfig):
    """Shared geometry for text, patch and point encoders."""

    model_type = "coai_encoder"

    dim: int = 256
    heads: int = 8
    hidden_dim: int = 768
    layers: int = 4
    activation: Activation = "gelu"

    def __post_init__(self) -> None:
        if min(self.dim, self.heads, self.hidden_dim, self.layers) < 1 or self.dim % self.heads:
            raise ValueError("Encoder dimensions must be positive with equal head widths")
