"""Music-JEPA geometry and training options from https://arxiv.org/abs/2607.22000."""

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class MusicJEPAConfig(PretrainedConfig):
    """One segment has 'frames' frames. Training uses two adjacent segments.

    Defaults follow the authors' music_jepa_prior_ema.yaml configuration.
    https://github.com/ZZWaang/music-jepa/tree/main/configs/jepa
    """

    model_type = "coai_music_jepa"
    frames: int = 200
    mel_bins: int = 229
    pitches: int = 88
    time_patch: int = 25
    mel_patch: int = 15
    pitch_patch: int = 6
    spec_pad: float = -80.0
    dim: int = 256
    hidden_dim: int = 512
    heads: int = 4
    layers: int = 12
    action_layers: int = 8
    predictor_layers: int = 6
    action_prior: str = "ema"
    prior_weight: float = 0.5
    momentum: float = 0.95

    def __post_init__(self):
        sizes = (self.frames, self.mel_bins, self.pitches, self.time_patch, self.mel_patch,
                 self.pitch_patch, self.dim, self.hidden_dim, self.heads, self.layers,
                 self.action_layers, self.predictor_layers)
        if any(type(x) is not int or x < 1 for x in sizes):
            raise ValueError("All sizes and layer counts must be positive integers")
        if self.frames % self.time_patch:
            raise ValueError("Time patches must tile each segment exactly")
        if self.dim % 4 or self.dim % self.heads:
            raise ValueError("dim must be divisible by four and by heads")
        if self.action_prior not in ("ema", "student", "none"):
            raise ValueError("Choose an ema, student or none action_prior")
        if not all(type(x) in (float, int) and math.isfinite(x)
                   for x in (self.momentum, self.prior_weight, self.spec_pad)):
            raise ValueError("Expected finite momentum, prior weight and padding")
        if not 0 <= self.momentum <= 1 or self.prior_weight < 0:
            raise ValueError("Expected momentum in [0, 1] and nonnegative prior weight")

    @property
    def time_bins(self):
        return self.frames // self.time_patch

    @property
    def state_columns(self):
        return (self.mel_bins + self.mel_patch - 1) // self.mel_patch

    @property
    def action_columns(self):
        return (self.pitches + self.pitch_patch - 1) // self.pitch_patch
