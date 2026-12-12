"""Configuration for a staged residual image backbone."""

from dataclasses import dataclass

from ...configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class ResNetConfig(PretrainedConfig):
    """Set the number of residual units at each spatial scale."""

    model_type = "coai_resnet"
    num_labels: int = 1000
    depths: tuple[int, ...] = (2, 2, 2, 2)
    width: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(self, "depths", tuple(self.depths))
        if not self.depths or min(*self.depths, self.width, self.num_labels) < 1:
            raise ValueError("Invalid residual network geometry")
