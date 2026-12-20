"""Procedural video encoder configuration from https://arxiv.org/abs/2606.23256."""

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class PJEPAConfig(PretrainedConfig):
    """Configure P-JEPA over extracted frame features.

    Each attention head rotates two disjoint channel groups. The final
    channels stay unrotated if the projection exceeds twice the axis width.
    """

    model_type = "coai_pjepa"
    input_dim: int = 128
    dim: int = 96
    hidden_dim: int = 256
    heads: int = 4
    layers: int = 4
    predictor_layers: int = 2
    axis_dim: int | None = None
    mask_ratio: float = 0.6
    momentum: float = 0.996

    def __post_init__(self):
        shape = (self.input_dim, self.dim, self.hidden_dim, self.heads, self.layers, self.predictor_layers)
        if any(type(v) is not int or v <= 0 for v in shape) or self.dim % self.heads:
            raise ValueError("Expected positive sizes and evenly partitioned heads")
        axis = self.rotary_width
        if type(axis) is not int or axis < 2 or axis % 2 or axis * 2 > self.dim // self.heads:
            raise ValueError("Two even rotary axes must fit inside each head")
        if not 0 < self.mask_ratio < 1 or not 0 <= self.momentum <= 1:
            raise ValueError("Invalid masking or EMA rate")

    @property
    def rotary_width(self) -> int:
        return self.dim // self.heads // 4 * 2 if self.axis_dim is None else self.axis_dim
