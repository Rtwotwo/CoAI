"""Serializable architecture choices for the CoAI DIAMOND family."""

from dataclasses import dataclass
import math
from typing import Literal

from ...configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class DiamondConfig(PretrainedConfig):
    """Build a discrete-action pixel world model and its recurrent policy.

    Channels and history specify the observation contract. Spatial dimensions
    are inferred at runtime. The two backbones share an action/time embedding
    interface and both support EDM denoising and straight-path flow matching.

    Defaults target small experiments. The transformer width must be a multiple
    of four times the query head count for the two spatial rotary axes.
    """

    model_type = "coai_diamond"

    num_actions: int = 4
    channels: int = 3
    history: int = 4
    backbone: Literal["unet", "dit"] = "unet"
    objective: Literal["edm", "flow"] = "edm"

    widths: tuple[int, ...] = (32, 64, 64)
    blocks_per_level: int = 2
    groups: int = 8
    condition_dim: int = 128
    hidden_dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    patch_size: int = 4
    transformer_dim: int = 128
    transformer_layers: int = 4
    rope_base: float = 10000.0
    attention_chunk: int = 256
    checkpoint_blocks: bool = False

    sigma_data: float = 0.5
    sigma_min: float = 0.002
    sigma_max: float = 5.0
    log_sigma_mean: float = -0.4
    log_sigma_std: float = 1.2
    offset_noise: float = 0.1
    rho: float = 7.0
    flow_time_mean: float = 0.0
    flow_time_std: float = 1.0

    def __post_init__(self):
        integers = (
            self.num_actions, self.channels, self.history, self.blocks_per_level,
            self.groups, self.condition_dim, self.hidden_dim, self.heads, self.kv_heads,
            self.patch_size, self.transformer_dim, self.transformer_layers, self.attention_chunk,
        )
        if not self.widths or any(type(n) is not int or n < 1 for n in (*integers, *self.widths)):
            raise ValueError("Sizes and block counts must be positive integers")
        if self.num_actions < 2 or min(self.widths) < 4:
            raise ValueError("Provide at least two actions and four feature channels per level")
        if self.condition_dim < 4 or self.condition_dim % 2:
            raise ValueError("Fourier conditioning needs a positive even width of at least four")
        if self.backbone not in ("unet", "dit") or self.objective not in ("edm", "flow"):
            raise ValueError("Choose unet or dit and edm or flow")
        if self.backbone == "dit":
            if self.transformer_dim % (4 * self.heads) or self.heads % self.kv_heads:
                raise ValueError("Incompatible 2D rotary or grouped-query geometry")
        elif self.widths[-1] % self.heads:
            raise ValueError("Bottleneck channels must divide evenly across heads")
        values = (
            self.sigma_min, self.sigma_max, self.sigma_data, self.log_sigma_mean,
            self.log_sigma_std, self.offset_noise, self.rho, self.rope_base,
            self.flow_time_mean, self.flow_time_std,
        )
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Diffusion parameters must be finite")
        if not 0 < self.sigma_min < self.sigma_max or self.sigma_data <= 0 or self.rho <= 0:
            raise ValueError("Invalid EDM noise schedule")
        if min(self.log_sigma_std, self.offset_noise, self.flow_time_std) < 0 or self.rope_base <= 1:
            raise ValueError("Invalid standard deviation or rotary base")

    @classmethod
    def from_dict(cls, values: dict):
        """Restore immutable widths after JSON converts a tuple into a list."""
        options = dict(values)
        if "widths" in options:
            options["widths"] = tuple(options["widths"])
        return super().from_dict(options)
