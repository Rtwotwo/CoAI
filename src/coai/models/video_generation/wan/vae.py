"""Native PyTorch implementation of the Wan2.1 causal video autoencoder.

Architecture, temporal schedule and channel statistics
https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py

Checkpoint layout, posterior and diffusion-space scaling
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/autoencoder_kl_wan.py
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/vae.py
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/wan/pipeline_wan_i2v.py
"""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class WanVAEConfig:
    """Configure the four resolution stages of a Wan2.1 RGB video VAE."""

    base_dim: int = 8
    latent_channels: int = 4
    num_res_blocks: int = 1
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    dropout: float = 0.0
    latents_mean: tuple[float, ...] = (0.0,) * 4
    latents_std: tuple[float, ...] = (1.0,) * 4

    temporal_downsample: ClassVar = (False, True, True)
    temporal_compression_ratio: ClassVar[int] = 4
    spatial_compression_ratio: ClassVar[int] = 8

    def __post_init__(self):
        for name in ("dim_mult", "latents_mean", "latents_std"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        sizes = (self.base_dim, self.latent_channels, self.num_res_blocks, *self.dim_mult)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Channel counts, multipliers and residual block counts must be positive integers")
        if len(self.dim_mult) != 4 or any(self.base_dim * m < 2 for m in self.dim_mult[1:]):
            raise ValueError("dim_mult must define four stages with at least two channels before each upsampler")
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be in [0, 1]")
        if len(self.latents_mean) != self.latent_channels or len(self.latents_std) != self.latent_channels:
            raise ValueError("latents_mean and latents_std must each have latent_channels entries")
        if not all(isfinite(v) for v in self.latents_mean):
            raise ValueError("latents_mean must be finite")
        if not all(isfinite(v) and v > 0 for v in self.latents_std):
            raise ValueError("latents_std must be finite and positive")

    @classmethod
    def tiny(cls) -> "WanVAEConfig":
        """Return a small CPU configuration with identity latent scaling."""
        return cls()

    @classmethod
    def wan21(cls) -> "WanVAEConfig":
        """Return the released Wan2.1 VAE dimensions and channel statistics."""
        return cls(
            base_dim=96,
            latent_channels=16,
            num_res_blocks=2,
            latents_mean=(
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ),
            latents_std=(
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ),
        )


class WanDiagonalGaussian:
    """Diagonal posterior in unnormalized VAE coordinates."""

    def __init__(self, parameters: Tensor):
        self.parameters = parameters
        self.mean, logvar = parameters.chunk(2, dim=1)
        self.logvar = logvar.clamp(-30.0, 20.0)

    @property
    def std(self) -> Tensor:
        return (0.5 * self.logvar).exp()

    @property
    def var(self) -> Tensor:
        return self.logvar.exp()

    def mode(self) -> Tensor:
        return self.mean

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        """Draw a reparameterized sample, optionally with a private generator."""
        device = self.mean.device if generator is None else generator.device
        noise = torch.randn(self.mean.shape, generator=generator, device=device, dtype=self.mean.dtype)
        return self.mean + self.std * noise.to(self.mean.device)


# One dictionary per clip. Module keys keep history local to its producer even
# when the first chunk skips the temporal resamplers.
_History = dict[nn.Module, Tensor]


class _CausalConv3d(nn.Conv3d):
    """Three temporal taps with zero history at the beginning of a clip."""

    def __init__(self, in_channels: int, out_channels: int, spatial_kernel: int = 3):
        super().__init__(in_channels, out_channels, (3, spatial_kernel, spatial_kernel))

    def forward(self, x: Tensor, history: _History) -> Tensor:
        previous = history.get(self)
        missing = 2
        if previous is not None:
            missing -= previous.size(2)
            x = torch.cat((previous, x), dim=2)
        # Copy the tail so a view cannot retain an entire chunk during inference.
        # Keep the graph intact for gradients through earlier chunks.
        history[self] = x[:, :, -2:].clone()
        p = self.kernel_size[1] // 2
        return super().forward(F.pad(x, (p, p, p, p, missing, 0)))


class _RMSNorm(nn.Module):
    def __init__(self, channels: int, *, spatial: bool = False):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones((channels,) + (1,) * (2 if spatial else 3)))
        self.scale = channels**0.5

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=1) * self.scale * self.gamma


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.norm1 = _RMSNorm(in_channels)
        self.conv1 = _CausalConv3d(in_channels, out_channels)
        self.norm2 = _RMSNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _CausalConv3d(out_channels, out_channels)
        self.conv_shortcut = (
            nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, history: _History) -> Tensor:
        skip = self.conv_shortcut(x)
        x = self.conv1(F.silu(self.norm1(x)), history)
        x = self.dropout(F.silu(self.norm2(x)))
        return self.conv2(x, history) + skip


class _SpatialAttention(nn.Module):
    """Single-head attention over pixels, with independent frames."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = _RMSNorm(channels, spatial=True)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, h, w = x.shape
        frames = x.transpose(1, 2).reshape(b * t, c, h, w)
        qkv = self.to_qkv(self.norm(frames)).reshape(b * t, 1, 3 * c, h * w)
        q, k, v = qkv.transpose(2, 3).contiguous().chunk(3, dim=-1)
        output = F.scaled_dot_product_attention(q, k, v)
        frames = output.transpose(2, 3).reshape(b * t, c, h, w)
        # Put the projection first to preserve its layout for the next channel reduction.
        return self.proj(frames).reshape(b, t, c, h, w).transpose(1, 2) + x


class _MidBlock(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        # Match both the initialization and checkpoint order of the Diffusers middle block.
        first = _ResidualBlock(channels, channels, dropout)
        self.attentions = nn.ModuleList([_SpatialAttention(channels)])
        self.resnets = nn.ModuleList([first, _ResidualBlock(channels, channels, dropout)])

    def forward(self, x: Tensor, history: _History) -> Tensor:
        x = self.resnets[0](x, history)
        x = self.attentions[0](x)
        return self.resnets[1](x, history)


def _framewise(layer: nn.Module, x: Tensor) -> Tensor:
    """Apply a 2D resampler to each frame in a batch."""
    b, _, t, _, _ = x.shape
    frames = layer(x.transpose(1, 2).flatten(0, 1))
    return frames.unflatten(0, (b, t)).transpose(1, 2)


class _Downsample(nn.Module):
    def __init__(self, channels: int, temporal: bool):
        super().__init__()
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(channels, channels, 3, stride=2),
        )
        self.time_conv = nn.Conv3d(channels, channels, (3, 1, 1), stride=(2, 1, 1)) if temporal else None

    def forward(self, x: Tensor, history: _History) -> Tensor:
        x = _framewise(self.resample, x)
        if self.time_conv is None:
            return x
        # The first frame passes through and seeds the next stride-two window.
        previous = history.get(self)
        history[self] = x[:, :, -1:].clone()
        if previous is None:
            return x
        return self.time_conv(torch.cat((previous, x), dim=2))


class _NearestUpsample(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.interpolate(x.float(), scale_factor=2, mode="nearest-exact").to(x.dtype)


class _Upsample(nn.Module):
    def __init__(self, channels: int, temporal: bool):
        super().__init__()
        self.resample = nn.Sequential(
            _NearestUpsample(),
            nn.Conv2d(channels, channels // 2, 3, padding=1),
        )
        self.time_conv = _CausalConv3d(channels, 2 * channels, spatial_kernel=1) if temporal else None

    def forward(self, x: Tensor, history: _History, first: bool) -> Tensor:
        # The first latent bypasses temporal expansion and contributes no
        # history to time_conv. Each later step interleaves its two predictions.
        if self.time_conv is not None and not first:
            b, c, t, h, w = x.shape
            x = self.time_conv(x, history).reshape(b, 2, c, t, h, w)
            x = x.permute(0, 2, 3, 1, 4, 5).reshape(b, c, 2 * t, h, w)
        return _framewise(self.resample, x)


class _Encoder(nn.Module):
    def __init__(self, config: WanVAEConfig):
        super().__init__()
        channels = config.base_dim
        self.conv_in = _CausalConv3d(3, channels)
        # The Diffusers encoder numbers all residual and downsampling layers
        # consecutively, while the decoder groups its layers by resolution.
        self.down_blocks = nn.ModuleList()
        for stage, multiplier in enumerate(config.dim_mult):
            width = config.base_dim * multiplier
            for _ in range(config.num_res_blocks):
                self.down_blocks.append(_ResidualBlock(channels, width, config.dropout))
                channels = width
            if stage < len(config.temporal_downsample):
                self.down_blocks.append(_Downsample(channels, config.temporal_downsample[stage]))
        self.mid_block = _MidBlock(channels, config.dropout)
        self.norm_out = _RMSNorm(channels)
        self.conv_out = _CausalConv3d(channels, 2 * config.latent_channels)

    def forward(self, x: Tensor, history: _History) -> Tensor:
        x = self.conv_in(x, history)
        for layer in self.down_blocks:
            x = layer(x, history)
        x = self.mid_block(x, history)
        return self.conv_out(F.silu(self.norm_out(x)), history)


class _UpBlock(nn.Module):
    def __init__(self, config: WanVAEConfig, in_channels: int, out_channels: int, temporal: bool | None):
        super().__init__()
        self.resnets = nn.ModuleList()
        for _ in range(config.num_res_blocks + 1):
            self.resnets.append(_ResidualBlock(in_channels, out_channels, config.dropout))
            in_channels = out_channels
        self.upsamplers = None if temporal is None else nn.ModuleList([_Upsample(out_channels, temporal)])

    def forward(self, x: Tensor, history: _History, first: bool) -> Tensor:
        for block in self.resnets:
            x = block(x, history)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x, history, first)
        return x


class _Decoder(nn.Module):
    def __init__(self, config: WanVAEConfig):
        super().__init__()
        channels = config.base_dim * config.dim_mult[-1]
        self.conv_in = _CausalConv3d(config.latent_channels, channels)
        self.mid_block = _MidBlock(channels, config.dropout)
        self.up_blocks = nn.ModuleList()
        upsample = (*reversed(config.temporal_downsample), None)
        for multiplier, temporal in zip(reversed(config.dim_mult), upsample):
            width = config.base_dim * multiplier
            self.up_blocks.append(_UpBlock(config, channels, width, temporal))
            channels = width if temporal is None else width // 2
        self.norm_out = _RMSNorm(channels)
        self.conv_out = _CausalConv3d(channels, 3)

    def forward(self, x: Tensor, history: _History, first: bool) -> Tensor:
        x = self.conv_in(x, history)
        x = self.mid_block(x, history)
        for block in self.up_blocks:
            x = block(x, history, first)
        return self.conv_out(F.silu(self.norm_out(x)), history)


def _check_tensor(x: Tensor, name: str, channels: int) -> None:
    if x.ndim != 5 or x.size(1) != channels or min(x.shape) < 1:
        raise ValueError(f"{name} must have nonempty shape [B, {channels}, T, H, W]")
    if not x.is_floating_point():
        raise ValueError(f"{name} must have a floating point dtype")


class WanVideoVAE(nn.Module):
    """Wan2.1 video autoencoder with explicit conversion to diffusion latents.

    Each encode or decode call processes a complete batch of clips. Temporal
    history is shared across chunks within the call and discarded on return.
    """

    def __init__(self, config: WanVAEConfig):
        super().__init__()
        self.config = config
        channels = config.latent_channels
        self.encoder = _Encoder(config)
        self.quant_conv = nn.Conv3d(2 * channels, 2 * channels, 1)
        self.post_quant_conv = nn.Conv3d(channels, channels, 1)
        self.decoder = _Decoder(config)

    def encode(self, video: Tensor) -> WanDiagonalGaussian:
        """Encode [B, 3, 4k+1, H, W] RGB video into a raw latent posterior."""
        _check_tensor(video, "video", 3)
        step = self.config.temporal_compression_ratio
        spatial = self.config.spatial_compression_ratio
        if (video.size(2) - 1) % step:
            raise ValueError("video frame count must be 4k+1")
        if video.size(3) % spatial or video.size(4) % spatial:
            raise ValueError("video height and width must be multiples of 8")

        history: _History = {}
        chunks = [self.encoder(video[:, :, :1], history)]
        for start in range(1, video.size(2), step):
            chunks.append(self.encoder(video[:, :, start : start + step], history))
        return WanDiagonalGaussian(self.quant_conv(torch.cat(chunks, dim=2)))

    def decode(self, latents: Tensor) -> Tensor:
        """Decode raw latents [B, C, k+1, h, w] to RGB video in [-1, 1]."""
        _check_tensor(latents, "latents", self.config.latent_channels)
        history: _History = {}
        frames = self.post_quant_conv(latents).split(1, dim=2)
        chunks = [self.decoder(frame, history, first=(i == 0)) for i, frame in enumerate(frames)]
        return torch.cat(chunks, dim=2).clamp(-1.0, 1.0)

    def _statistics(self, latents: Tensor) -> tuple[Tensor, Tensor]:
        _check_tensor(latents, "latents", self.config.latent_channels)
        mean = latents.new_tensor(self.config.latents_mean).view(1, -1, 1, 1, 1)
        std = latents.new_tensor(self.config.latents_std).view(1, -1, 1, 1, 1)
        return mean, std.reciprocal()

    def normalize(self, latents: Tensor) -> Tensor:
        """Map raw VAE latents to the channel scale used by the denoiser."""
        mean, inv_std = self._statistics(latents)
        return (latents - mean) * inv_std

    def denormalize(self, latents: Tensor) -> Tensor:
        """Convert denoiser output to the raw latent scale expected by decode."""
        mean, inv_std = self._statistics(latents)
        return latents / inv_std + mean

    def forward(
        self, video: Tensor, *, sample_posterior: bool = False, generator: torch.Generator | None = None
    ) -> Tensor:
        """Reconstruct a clip from the posterior mode or a posterior sample."""
        posterior = self.encode(video)
        latents = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(latents)
