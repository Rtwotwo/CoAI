"""Configuration for a joint-embedding predictive video encoder."""
# V-JEPA reference: https://github.com/facebookresearch/jepa

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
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
    # Keep the earlier parameter layout available for existing checkpoints.
    reference_vit: bool = False
    uniform_power: bool = False
    mask_tokens: int = 1
    fixed_grid: tuple[int, int, int] | None = None

    def to_dict(self):
        """Keep legacy snapshots byte-for-byte compatible at the field level."""
        values = super().to_dict()
        if self.fixed_grid is None:
            values.pop("fixed_grid")
        return values

    def __post_init__(self):
        if self.fixed_grid is not None:
            if (self.model_type != "coai_vjepa" or not self.reference_vit
                    or not isinstance(self.fixed_grid, (list, tuple)) or len(self.fixed_grid) != 3
                    or any(type(v) is not int or v < 1 for v in self.fixed_grid)):
                raise ValueError("A fixed video table requires a reference ViT and three grid dimensions")
            object.__setattr__(self, "fixed_grid", tuple(self.fixed_grid))
        if type(self.mask_tokens) is not int or self.mask_tokens < 0:
            raise ValueError("Specify zero for diffused targets or a positive mask token count")
        if type(self.reference_vit) is not bool or type(self.uniform_power) is not bool:
            raise ValueError("Expected boolean layout and frequency flags")
        if self.model_type != "coai_vjepa" and (self.reference_vit or self.uniform_power or self.mask_tokens != 1):
            raise ValueError("Video ViT reference options apply only to the original V-JEPA family")
        if self.uniform_power and not self.reference_vit:
            raise ValueError("Uniform frequency allocation requires the reference ViT")
        if self.reference_vit and not self.uniform_power and (self.dim % 8 or self.predictor_dim % 8):
            raise ValueError("Default 3D position allocation needs widths divisible by eight")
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
