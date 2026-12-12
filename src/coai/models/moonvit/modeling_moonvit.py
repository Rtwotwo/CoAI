"""Grid-aware image and short-video encoding with temporal and spatial pooling."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ...nn import RotaryEmbedding
from .configuration_moonvit import MoonViTConfig


class AxialRotaryAttention(nn.Module):
    """Rotate separate half-heads along height and width, then attend over the clip."""

    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.dim, 3 * config.dim)
        self.rope = RotaryEmbedding(config.dim // config.heads // 2)
        self.output = nn.Linear(config.dim, config.dim)

    def rotate(self, states: Tensor) -> Tensor:
        """Map [batch, heads, frames, height, width, channels] to separate spatial phases."""
        rows, columns = states.chunk(2, dim=-1)
        rows = self.rope(rows.transpose(-3, -2)).transpose(-3, -2)
        return torch.cat((rows, self.rope(columns)), -1)

    def forward(self, hidden: Tensor, frame_mask: Tensor) -> Tensor:
        """Use every visible patch in the clip while keeping batch rows independent."""
        batch, frames, height, width, dim = hidden.shape
        qkv = self.qkv(hidden).unflatten(-1, (3, self.heads, -1))
        q, k, v = qkv.permute(4, 0, 5, 1, 2, 3, 6).unbind(0)
        valid = frame_mask.repeat_interleave(height * width, dim=1)[:, None, None, :]
        context = F.scaled_dot_product_attention(
            self.rotate(q).flatten(2, 4), self.rotate(k).flatten(2, 4), v.flatten(2, 4), attn_mask=valid,
        )
        return self.output(context.transpose(1, 2).reshape(batch, frames, height, width, dim))


class MoonViTBlock(nn.Module):
    """Apply spatially encoded attention and independent patch-wise feed-forward updates."""

    def __init__(self, config: MoonViTConfig):
        super().__init__()
        self.norm = nn.LayerNorm(config.dim)
        self.attention = AxialRotaryAttention(config)
        self.mlp = nn.Sequential(
            nn.LayerNorm(config.dim), nn.Linear(config.dim, config.hidden_dim),
            nn.GELU(), nn.Linear(config.hidden_dim, config.dim),
        )

    def forward(self, grid: Tensor, valid: Tensor) -> Tensor:
        grid = grid + self.attention(self.norm(grid), valid)
        return grid + self.mlp(grid)


class MoonViTModel(PreTrainedModel):
    """Encode images or clips to a sequence of language-width visual tokens.

    Accept [B,C,H,W] images or [B,T,C,H,W] videos. Each example has its own
    boolean frame validity mask. Temporal position uses a fixed sinusoidal
    signal and spatial coordinates use an interpolated table plus axial RoPE.
    """

    config_class = MoonViTConfig

    def __init__(self, config: MoonViTConfig):
        super().__init__(config)
        self.patch = nn.Conv2d(config.channels, config.dim, config.patch_size, stride=config.patch_size)
        self.positions = nn.Parameter(torch.randn(1, config.dim, config.position_grid, config.position_grid) * 0.02)
        self.blocks = nn.ModuleList(MoonViTBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.projector = nn.Sequential(
            nn.Linear(config.dim * config.merge_size ** 2, config.hidden_dim),
            nn.GELU(), nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, pixels: Tensor, frame_mask: Tensor | None = None) -> Tensor:
        """Pool visible frames and concatenate neighboring patches before projection."""
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        if pixels.ndim != 5 or not pixels.numel() or pixels.size(2) != self.config.channels:
            raise ValueError("Expected images or clips with the configured channel count")
        batch, frames, _, height, width = pixels.shape
        factor = self.config.merge_size
        size = self.config.patch_size * factor
        if height % size or width % size:
            raise ValueError("Image axes must contain whole merged patches")
        if frame_mask is None:
            frame_mask = torch.ones(batch, frames, device=pixels.device, dtype=torch.bool)
        if frame_mask.shape != (batch, frames) or frame_mask.dtype != torch.bool or not frame_mask.any(1).all():
            raise ValueError("Provide at least one visible frame per clip")
        visible = frame_mask[:, :, None, None, None]
        patches = self.patch(pixels.masked_fill(~visible, 0).flatten(0, 1))
        h, w = patches.shape[-2:]
        position = F.interpolate(self.positions.float(), (h, w), mode="bicubic", align_corners=False)
        grid = (patches + position.to(patches.dtype)).permute(0, 2, 3, 1).unflatten(0, (batch, frames))
        frequencies = 10000 ** (-torch.arange(0, self.config.dim, 2, device=pixels.device).float() / self.config.dim)
        time = (frame_mask.cumsum(1) - 1).clamp_min(0).float()
        angles = time[:, :, None] * frequencies
        temporal = torch.stack((angles.sin(), angles.cos()), -1).flatten(-2)
        grid = grid + temporal[:, :, None, None, :].to(grid.dtype)
        for block in self.blocks:
            grid = block(grid, frame_mask)
        pooled = self.norm(grid).masked_fill(~visible, 0).sum(1) / visible.sum(1)
        cells = pooled.reshape(batch, h // factor, factor, w // factor, factor, self.config.dim)
        merged = cells.permute(0, 1, 3, 2, 4, 5).reshape(batch, -1, factor ** 2 * self.config.dim)
        return self.projector(merged)
