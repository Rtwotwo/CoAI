"""Grid and projection dimensions of the spatiotemporal patch encoder."""
# Kimi-VL reference: https://arxiv.org/abs/2504.07491

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class MoonViTConfig(PretrainedConfig):
    """Use variable spatial grids, full clip attention and a fixed spatial merge."""

    model_type = "coai_moonvit"

    dim: int = 256
    hidden_dim: int = 768
    heads: int = 8
    layers: int = 4
    channels: int = 3
    patch_size: int = 14
    position_grid: int = 16
    merge_size: int = 2
    output_dim: int = 256

    def __post_init__(self) -> None:
        if min(self.dim, self.hidden_dim, self.heads, self.layers, self.channels, self.patch_size,
               self.position_grid, self.merge_size, self.output_dim) < 1 or self.dim % (self.heads * 4):
            raise ValueError("Expected positive dimensions and head width divisible by four")
