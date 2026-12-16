"""Image joint-embedding predictive architecture configuration."""
# I-JEPA reference: https://github.com/facebookresearch/ijepa

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import PretrainedConfig


@dataclass(frozen=True)
class IJepaConfig(PretrainedConfig):
    """Configure the image encoder, narrow predictor and multi-block objective."""

    model_type = "coai_ijepa"
    channels: int = 3
    patch_size: int = 16
    dim: int = 384
    heads: int = 6
    layers: int = 6
    hidden_dim: int = 1536
    predictor_dim: int = 192
    predictor_heads: int = 3
    predictor_layers: int = 3
    target_blocks: int = 4
    target_height: int = 2
    target_width: int = 2
    context_fraction: float = 0.75
    momentum: float = 0.996
    reference_vit: bool = False

    def __post_init__(self):
        if type(self.reference_vit) is not bool:
            raise ValueError("Expected a boolean ViT layout flag")
        sizes = (
            self.channels, self.patch_size, self.dim, self.heads, self.layers, self.hidden_dim,
            self.predictor_dim, self.predictor_heads, self.predictor_layers,
            self.target_blocks, self.target_height, self.target_width,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("All model and mask dimensions must be positive integers")
        if self.dim % self.heads or self.predictor_dim % self.predictor_heads:
            raise ValueError("Attention heads must divide their channel dimensions")
        if self.dim % 4 or self.predictor_dim % 4:
            raise ValueError("Spatial sine and cosine embeddings require complete axis pairs")
        if not 0 < self.context_fraction <= 1 or not 0 <= self.momentum <= 1:
            raise ValueError("Invalid context sampling fraction or teacher momentum")
