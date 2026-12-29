"""Wan2.1 text-conditioned video generation in normalized VAE coordinates.

https://github.com/Wan-Video/Wan2.1/tree/main/wan/configs
https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers
"""

from dataclasses import dataclass, field
import math

from ....configuration_utils import PretrainedConfig
from .transformer import WanTransformerConfig
from .vae import WanVAEConfig


@dataclass(frozen=True)
class WanConfig(PretrainedConfig):
    """A complete T2V denoiser and codec. Text encoder outputs are inputs."""

    model_type = "wan"
    transformer: WanTransformerConfig = field(default_factory=WanTransformerConfig)
    vae: WanVAEConfig = field(default_factory=WanVAEConfig)
    training_timesteps: int = 1000
    flow_shift: float = 3.0

    def __post_init__(self):
        if isinstance(self.transformer, dict):
            object.__setattr__(self, "transformer", WanTransformerConfig(**self.transformer))
        if isinstance(self.vae, dict):
            object.__setattr__(self, "vae", WanVAEConfig(**self.vae))
        if not isinstance(self.transformer, WanTransformerConfig) or not isinstance(self.vae, WanVAEConfig):
            raise TypeError("Provide Wan transformer and VAE configurations")
        if self.transformer.in_channels != self.vae.latent_channels or (
            self.transformer.out_channels != self.vae.latent_channels
        ):
            raise ValueError("T2V input, output and VAE latent channels must agree")
        if type(self.training_timesteps) is not int or self.training_timesteps < 1:
            raise ValueError("Expected a positive training time scale")
        if type(self.flow_shift) not in (float, int) or not 0 < self.flow_shift < math.inf:
            raise ValueError("Expected a finite positive flow shift")

    @classmethod
    def wan21(cls):
        """Wan2.1 T2V 1.3B at the 480p scheduling preset, without weights."""
        return cls(transformer=WanTransformerConfig.wan21(), vae=WanVAEConfig.wan21())

    def latent_shape(self, batch: int, frames: int, height: int, width: int):
        """Require exact causal time compression and a complete DiT patch grid."""
        if any(type(n) is not int or n < 1 for n in (batch, frames, height, width)):
            raise ValueError("Expected positive integer video dimensions")
        temporal = self.vae.temporal_compression_ratio
        spatial = self.vae.spatial_compression_ratio
        if (frames - 1) % temporal or height % spatial or width % spatial:
            raise ValueError("Wan2.1 requires 4k+1 frames and spatial dimensions divisible by eight")
        extent = ((frames - 1) // temporal + 1, height // spatial, width // spatial)
        for size, stride in zip(extent, self.transformer.patch_size, strict=True):
            if size % stride or size // stride > self.transformer.rope_max_seq_len:
                raise ValueError("Invalid latent patch grid or rotary axis length")
        return (batch, self.vae.latent_channels, *extent)
