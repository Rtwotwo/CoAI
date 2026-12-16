"""Vision transformer geometry and task settings."""
# Vision Transformer reference: https://arxiv.org/abs/2010.11929

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ...sequence_modeling.encoder import EncoderConfig
else:
    from ._standalone import (
        EncoderConfig,
    )


@dataclass(frozen=True)
class ViTConfig(EncoderConfig):
    """Configure a square reference grid with interpolation at other resolutions."""

    model_type = "coai_vit"
    image_size: int = 224
    patch_size: int = 16
    channels: int = 3
    num_labels: int = 1000

    def __post_init__(self) -> None:
        super().__post_init__()
        if min(self.image_size, self.patch_size, self.channels, self.num_labels) < 1:
            raise ValueError("Image dimensions and label count must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("Reference size must be divisible by patch size")
