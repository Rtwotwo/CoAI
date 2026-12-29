"""Configuration for a staged residual image backbone."""
# Residual networks reference: https://arxiv.org/abs/1512.03385

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class ResNetConfig(PretrainedConfig):
    """Set the number of residual units at each spatial scale."""

    model_type = "coai_resnet"
    num_labels: int = 1000
    depths: tuple[int, ...] = (2, 2, 2, 2)
    width: int = 64

    block_type: str = "basic"
    channels: int = 3
    groups: int = 1
    base_width: int = 64
    output_stride: int = 32
    zero_init_residual: bool = False

    @classmethod
    def for_depth(cls, depth: int, **options):
        """Build one of the established four-stage ImageNet configurations."""
        layouts = {
            18: (2, 2, 2, 2),
            34: (3, 4, 6, 3),
            50: (3, 4, 6, 3),
            101: (3, 4, 23, 3),
            152: (3, 8, 36, 3),
        }
        if depth not in layouts:
            raise ValueError("Unsupported residual network depth")
        kind = "basic" if depth < 50 else "bottleneck"
        return cls(depths=layouts[depth], block_type=kind, **options)

    def __post_init__(self) -> None:
        object.__setattr__(self, "depths", tuple(self.depths))
        if self.block_type not in ("basic", "bottleneck"):
            raise ValueError("Unknown residual block")
        if self.block_type == "basic" and (self.groups != 1 or self.base_width != 64):
            raise ValueError("Only bottlenecks support grouped spatial projections")
        if self.output_stride not in (4, 8, 16, 32):
            raise ValueError("Expected a power-of-two output stride between 4 and 32")
        dimensions = (*self.depths, self.width, self.num_labels, self.channels, self.groups, self.base_width)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("ResNet dimensions must be positive integers")
        if not self.depths or min(*self.depths, self.width, self.num_labels) < 1:
            raise ValueError("Invalid residual network geometry")
