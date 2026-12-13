"""Configuration for a joint-embedding predictive video encoder."""
# V-JEPA reference: https://github.com/facebookresearch/jepa

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ...configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class VJEPAConfig(PretrainedConfig):
    """The input clip must tile exactly into non-overlapping 3D patches."""

    model_type = "coai_vjepa"

    channels: int = 3
    patch_size: int = 8
    tubelet_size: int = 2
    dim: int = 192
    layers: int = 4
    heads: int = 6
    hidden_dim: int = 576
    predictor_dim: int = 96
    predictor_layers: int = 2
    predictor_heads: int = 3
    momentum: float = 0.996

    def __post_init__(self):
        sizes = (
            self.channels, self.patch_size, self.tubelet_size, self.dim, self.layers,
            self.heads, self.hidden_dim, self.predictor_dim, self.predictor_layers, self.predictor_heads,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("All patch, encoder and predictor dimensions must be positive")
        if self.dim % self.heads or self.predictor_dim % self.predictor_heads:
            raise ValueError("Encoder and predictor widths must divide into complete attention heads")
        if min(self.dim, self.predictor_dim) < 6 or not 0 <= self.momentum < 1:
            raise ValueError("Expected at least one sine/cosine pair per axis and a valid EMA factor")
