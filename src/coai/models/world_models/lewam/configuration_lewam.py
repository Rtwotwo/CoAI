"""LeWAM simulation defaults from https://arxiv.org/abs/2610.12818, Appendix A."""

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig
from ....losses.sigreg import validate_sigreg_options


@dataclass(frozen=True)
class LeWAMConfig(PretrainedConfig):
    """A dynamics step consumes K raw actions. The policy proposes C >= K."""

    model_type = "coai_lewam"
    action_dim: int = 2
    history: int = 2
    frameskip: int = 5
    chunk_size: int = 10
    channels: int = 3
    stem_width: int = 64
    keypoints: int = 32
    dim: int = 192
    heads: int = 4
    layers: int = 4
    dropout: float = 0.1
    time_dim: int = 128
    condition_dim: int = 512
    projections: int = 1024
    sigreg_weight: float = 0.04
    integration_steps: int = 8
    sigreg_backend: str = "torch"
    sigreg_quadrature: str = "legacy"
    sigreg_chunk_size: int = 64

    def __post_init__(self):
        validate_sigreg_options(self.sigreg_backend, self.sigreg_quadrature, self.sigreg_chunk_size)
        sizes = (self.action_dim, self.history, self.frameskip, self.chunk_size,
                 self.channels, self.stem_width, self.keypoints, self.dim, self.heads,
                 self.layers, self.time_dim, self.condition_dim, self.projections,
                 self.integration_steps)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Positive integer dimensions required")
        if self.chunk_size < self.frameskip or self.dim % self.heads or self.time_dim % 2:
            raise ValueError("Check the chunk horizon, attention head size and sinusoidal pairs")
        if not 0 <= self.dropout < 1 or not 0 <= self.sigreg_weight < math.inf:
            raise ValueError("Invalid dropout probability or SIGReg weight")
