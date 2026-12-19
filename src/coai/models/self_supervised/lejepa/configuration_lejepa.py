"""Multi-view LeJEPA settings for teacher-free representation learning."""
# LeJEPA reference: https://arxiv.org/abs/2511.08544

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig
from ....losses.sigreg import validate_sigreg_options


@dataclass(frozen=True)
class LeJEPAConfig(PretrainedConfig):
    """The global views define the centroid and local views regress toward it."""

    model_type = "coai_lejepa"
    channels: int = 3
    patch_size: int = 8
    dim: int = 128
    heads: int = 4
    layers: int = 3
    hidden_dim: int = 384
    projection_dim: int = 64
    global_views: int = 2
    projections: int = 128
    sigreg_weight: float = 0.05
    sigreg_backend: str = "torch"
    sigreg_quadrature: str = "legacy"
    sigreg_chunk_size: int = 64

    def __post_init__(self):
        validate_sigreg_options(self.sigreg_backend, self.sigreg_quadrature, self.sigreg_chunk_size)
        sizes = (self.channels, self.patch_size, self.dim, self.heads, self.layers, self.hidden_dim,
                 self.projection_dim, self.global_views, self.projections)
        if any(type(s) is not int or s < 1 for s in sizes) or self.dim % 4 or self.dim % self.heads:
            raise ValueError("Expected positive sizes and complete attention heads and 2D coordinates")
        if not 0 < self.sigreg_weight < math.inf:
            raise ValueError("SIGReg needs a positive finite weight")
