"""Audio-video JEPA geometry based on https://arxiv.org/abs/2606.25225."""

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class MJEPAConfig(PretrainedConfig):
    """Audio follows [B,1,F,T] and video follows [B,T,C,H,W]."""

    model_type = "coai_mjepa"
    dim: int = 96
    hidden_dim: int = 256
    heads: int = 4
    layers: int = 4
    targets: tuple[int, ...] = (2, 4)
    predictor_layers: int = 2
    audio_patch: int = 4
    video_patch: int = 8
    tubelet: int = 2
    video_channels: int = 3
    max_axis: int = 128
    mask_ratio: float = 0.5
    momentum: float = 0.996

    def __post_init__(self):
        widths = (self.dim, self.hidden_dim, self.heads, self.layers, self.predictor_layers,
                  self.audio_patch, self.video_patch, self.tubelet, self.video_channels, self.max_axis)
        if any(type(v) is not int or v < 1 for v in (*widths, *self.targets)) or self.dim % self.heads:
            raise ValueError("Expected positive geometry and complete attention heads")
        if tuple(sorted(set(self.targets))) != self.targets or not self.targets or self.targets[-1] != self.layers:
            raise ValueError("Select increasing one-based target layers ending at the final layer")
        if not 0 < self.mask_ratio < 1 or not 0 <= self.momentum <= 1:
            raise ValueError("Invalid corruption or teacher momentum")

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if "targets" in options:
            options["targets"] = tuple(options["targets"])
        return super().from_dict(options)
