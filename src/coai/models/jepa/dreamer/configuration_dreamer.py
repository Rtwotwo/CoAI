"""Dimensions and loss coefficients for a categorical latent world model."""
# DreamerV3 reference: https://arxiv.org/abs/2301.04104

from dataclasses import dataclass
import math

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import (
        PretrainedConfig,
    )


@dataclass(frozen=True)
class DreamerConfig(PretrainedConfig):
    """Discrete action control from vector or channel-first image observations."""

    model_type = "coai_dreamer"

    num_actions: int
    observation_shape: tuple[int, ...] = (8,)
    hidden_dim: int = 128
    deterministic_dim: int = 128
    categories: int = 16
    classes: int = 16
    image_width: int = 32
    bins: int = 255
    support: float = 20.0
    unimix: float = 0.01
    free_nats: float = 1.0
    dynamics_weight: float = 0.5
    representation_weight: float = 0.1
    discount: float = 0.997
    trace_decay: float = 0.95
    entropy_weight: float = 3e-4
    slow_decay: float = 0.98
    percentile_decay: float = 0.99

    @property
    def feature_dim(self) -> int:
        return self.deterministic_dim + self.categories * self.classes

    @property
    def is_image(self) -> bool:
        return len(self.observation_shape) == 3

    def __post_init__(self):
        sizes = (self.num_actions, *self.observation_shape, self.hidden_dim, self.deterministic_dim,
                 self.categories, self.classes, self.bins, self.image_width)
        if any(type(x) is not int or x < 1 for x in sizes) or min(self.num_actions, self.classes, self.bins) < 2:
            raise ValueError("Expected positive dimensions and nontrivial categorical supports")
        if len(self.observation_shape) not in (1, 3):
            raise ValueError("Expected shape (features,) or (channels,height,width)")
        if self.is_image and min(self.observation_shape[1:]) < 4:
            raise ValueError("Images need a spatial extent of at least four")
        if not 0 < self.support <= 40 or self.bins < 3 or self.bins % 2 == 0:
            raise ValueError("Use an odd number of bins spanning a finite symmetric symlog support")
        if not all(0 <= x < 1 for x in (self.unimix, self.slow_decay, self.percentile_decay)):
            raise ValueError("Invalid categorical mixture or moving average decay")
        if not 0 <= self.discount <= 1 or not 0 <= self.trace_decay <= 1:
            raise ValueError("Discount and trace decay must be probabilities")
        weights = (self.free_nats, self.dynamics_weight, self.representation_weight, self.entropy_weight)
        if not all(0 <= x < math.inf for x in weights):
            raise ValueError("Nonnegative finite loss coefficients required")

    @classmethod
    def from_dict(cls, values: dict):
        options = dict(values)
        if "observation_shape" in options:
            options["observation_shape"] = tuple(options["observation_shape"])
        return super().from_dict(options)
