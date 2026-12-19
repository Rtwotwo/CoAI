"""Geometry of LeWorldModel. See https://arxiv.org/abs/2603.19312, Appendix A."""

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig
from ....losses.sigreg import validate_sigreg_options


@dataclass(frozen=True)
class LeWMConfig(PretrainedConfig):
    """Each action vector describes the transition between two sampled frames."""

    model_type = "coai_lewm"
    action_dim: int = 2
    image_size: int = 224
    patch_size: int = 14
    channels: int = 3
    dim: int = 192
    encoder_heads: int = 3
    encoder_layers: int = 12
    predictor_dim: int = 384
    predictor_heads: int = 16
    predictor_layers: int = 6
    projection_dim: int = 384
    history: int = 3
    dropout: float = 0.1
    projections: int = 1024
    sigreg_weight: float = 0.1
    sigreg_backend: str = "torch"
    sigreg_quadrature: str = "legacy"
    sigreg_chunk_size: int = 64

    def __post_init__(self):
        validate_sigreg_options(self.sigreg_backend, self.sigreg_quadrature, self.sigreg_chunk_size)
        sizes = (self.action_dim, self.image_size, self.patch_size, self.channels, self.dim,
                 self.encoder_heads, self.encoder_layers, self.predictor_dim, self.predictor_heads,
                 self.predictor_layers, self.projection_dim, self.history, self.projections)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("All dimensions must be positive integers")
        if self.dim % self.encoder_heads or self.predictor_dim % self.predictor_heads:
            raise ValueError("Encoder and predictor heads must tile their respective widths")
        if self.image_size % self.patch_size:
            raise ValueError("The patch grid must exactly tile each frame")
        if not 0 <= self.dropout < 1 or not 0 <= self.sigreg_weight < math.inf:
            raise ValueError("Invalid dropout or SIGReg weight")
