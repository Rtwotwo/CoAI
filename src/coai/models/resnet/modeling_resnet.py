"""Convolutional residual features and image classifiers."""

from torch import Tensor, nn
from torch.nn import functional as functional

from ...modeling_utils import PreTrainedModel
from .configuration_resnet import ResNetConfig


class ResidualUnit(nn.Module):
    """Two-convolution residual block with projection on resolution changes."""

    def __init__(self, channels: int, width: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, width, 3, stride, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
        )
        self.skip = nn.Identity() if channels == width and stride == 1 else nn.Sequential(
            nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return functional.relu(self.skip(inputs) + self.body(inputs))


class ResNetModel(PreTrainedModel):
    """Multi-resolution residual backbone with spatial feature outputs."""

    config_class = ResNetConfig

    def __init__(self, config: ResNetConfig):
        super().__init__(config)
        width, depths = config.width, config.depths
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 7, 2, 3, bias=False), nn.BatchNorm2d(width),
            nn.ReLU(), nn.MaxPool2d(3, 2, 1),
        )
        stages = []
        current = width
        for stage, depth in enumerate(depths):
            channels = width * 2 ** stage
            for index in range(depth):
                stride = 2 if index == 0 and stage else 1
                stages.append(ResidualUnit(current, channels, stride))
                current = channels
        self.blocks = nn.Sequential(*stages)

    def forward(self, images: Tensor) -> Tensor:
        """Return the final [batch, channels, height, width] feature map."""
        return self.blocks(self.stem(images))


class ResNetForImageClassification(ResNetModel):
    """Apply a classifier after global spatial pooling."""

    def __init__(self, config: ResNetConfig):
        super().__init__(config)
        channels = config.width * 2 ** (len(config.depths) - 1)
        self.head = nn.Linear(channels, config.num_labels)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(super().forward(images).mean((-2, -1)))


class ResNet(ResNetForImageClassification):
    """Preserve the original constructor and parameter layout."""

    def __init__(self, classes: int | ResNetConfig, depths: tuple[int, ...] = (2, 2, 2, 2), width: int = 64):
        config = classes if isinstance(classes, ResNetConfig) else ResNetConfig(classes, depths, width)
        super().__init__(config)
