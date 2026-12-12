"""Patch projection, vision transformer backbone and image classification head."""

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ...modeling_utils import PreTrainedModel
from ..encoder import Encoder, EncoderConfig
from .configuration_vit import ViTConfig


class PatchEmbedding(nn.Module):
    """Map nonoverlapping image patches into a row-major token grid."""

    def __init__(self, channels: int, dim: int, patch_size: int):
        super().__init__()
        if min(channels, dim, patch_size) < 1:
            raise ValueError("Invalid patch geometry")
        self.patch_size = patch_size
        self.projection = nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: Tensor) -> Tensor:
        """Reject partial border patches rather than silently cropping them."""
        if images.ndim != 4 or any(size % self.patch_size for size in images.shape[-2:]):
            raise ValueError("Both image axes must be divisible by patch_size")
        return self.projection(images).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Class-token vision encoder with interpolated two-dimensional positions."""

    def __init__(
        self, config: EncoderConfig, image_size: int = 224, patch_size: int = 16,
        channels: int = 3, classes: int | None = None,
    ):
        super().__init__()
        self.patch = PatchEmbedding(channels, config.dim, patch_size)
        if image_size < patch_size or image_size % patch_size:
            raise ValueError("Invalid reference resolution")
        side = image_size // patch_size
        self.dim = config.dim
        self.position = nn.Parameter(torch.randn(1, config.dim, side, side) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, config.dim) * 0.02)
        self.encoder = Encoder(config)
        self.head = nn.Identity() if classes is None else nn.Linear(config.dim, classes)

    def features(self, images: Tensor) -> Tensor:
        """Return all normalized tokens, starting with the global class feature."""
        patches = self.patch(images)
        shape = tuple(axis // self.patch.patch_size for axis in images.shape[-2:])
        positions = functional.interpolate(self.position.float(), size=shape, mode="bicubic",
                                           align_corners=False).to(patches.dtype)
        patches = patches + positions.flatten(2).transpose(1, 2)
        prefix = self.cls.to(patches.dtype).expand(patches.size(0), -1, -1)
        return self.encoder(torch.cat((prefix, patches), dim=1))

    def forward(self, images: Tensor) -> Tensor:
        """Return class logits or the global embedding when classes is omitted."""
        return self.head(self.features(images)[:, 0])


class ViTModel(PreTrainedModel):
    """Expose class and patch states without adding an image classifier."""

    config_class = ViTConfig

    def __init__(self, config: ViTConfig):
        super().__init__(config)
        self.vision = VisionTransformer(
            config, image_size=config.image_size, patch_size=config.patch_size, channels=config.channels,
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.vision.features(images)


class ViTForImageClassification(ViTModel):
    """Classify images from their normalized global representation."""

    def __init__(self, config: ViTConfig):
        super().__init__(config)
        self.classifier = nn.Linear(config.dim, config.num_labels)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(super().forward(images)[:, 0])
