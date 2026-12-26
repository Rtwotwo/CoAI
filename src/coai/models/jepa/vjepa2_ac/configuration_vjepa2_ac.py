"""Latent geometry and DROID post-training settings for V-JEPA 2-AC.

https://github.com/facebookresearch/vjepa2/blob/main/configs/train/vitg16/droid-256px-8f.yaml
https://github.com/facebookresearch/vjepa2/blob/main/src/models/ac_predictor.py
"""

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class VJEPA2ACConfig(PretrainedConfig):
    """Use a small patch grid by default. Each action and robot state has action_dim entries."""

    model_type = "coai_vjepa2_ac"
    grid_height: int = 2
    grid_width: int = 2
    dim: int = 32
    predictor_dim: int = 64
    predictor_heads: int = 4
    predictor_layers: int = 2
    action_dim: int = 7
    use_extrinsics: bool = False
    auto_steps: int = 2
    normalize_reps: bool = True
    loss_exp: float = 1.0

    def __post_init__(self):
        sizes = (self.grid_height, self.grid_width, self.dim, self.predictor_dim,
                 self.predictor_heads, self.predictor_layers, self.action_dim, self.auto_steps)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Use positive integer dimensions and rollout length")
        if self.predictor_dim % self.predictor_heads or self.predictor_dim // self.predictor_heads < 6:
            raise ValueError("Heads must tile the predictor width with at least one rotary pair per axis")
        if self.action_dim < 2:
            raise ValueError("The camera projection requires action_dim - 1 input features")
        if type(self.use_extrinsics) is not bool or type(self.normalize_reps) is not bool:
            raise ValueError("use_extrinsics and normalize_reps must be boolean")
        if self.normalize_reps and self.dim == 1:
            raise ValueError("Feature normalization requires at least two channels")
        if type(self.loss_exp) not in (float, int) or not 0 < self.loss_exp < math.inf:
            raise ValueError("Expected a finite positive loss exponent")

    @property
    def patches(self) -> int:
        """Number of row-major feature vectors per frame."""
        return self.grid_height * self.grid_width

    @classmethod
    def vit_giant(cls):
        """Match the released V-JEPA 2-AC ViT-g/16 predictor and 256-pixel input grid."""
        return cls(grid_height=16, grid_width=16, dim=1408, predictor_dim=1024,
                   predictor_heads=16, predictor_layers=24)
