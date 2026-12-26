"""Native Wan2.1 text-to-video diffusion transformer with Diffusers checkpoint names."""

# Architecture and 1.3B dimensions from the Wan team
# https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_t2v_1_3B.py
# Checkpoint layout, rotary channel order and token timesteps
# https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/transformer_wan.py
# https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/embeddings.py
# https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/transformer/config.json

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


__all__ = ["WanTransformerConfig", "WanTransformer3DModel"]


@dataclass(frozen=True)
class WanTransformerConfig:
    """Dimensions for a tiny CPU model or the published Wan2.1 T2V transformer."""

    in_channels: int = 4
    out_channels: int = 4
    text_dim: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    num_attention_heads: int = 2
    attention_head_dim: int = 32
    freq_dim: int = 32
    ffn_dim: int = 128
    num_layers: int = 2
    cross_attn_norm: bool = True
    qk_norm: str = "rms_norm_across_heads"
    eps: float = 1e-6
    rope_max_seq_len: int = 1024

    def __post_init__(self):
        if not isinstance(self.patch_size, (tuple, list)) or len(self.patch_size) != 3:
            raise ValueError("patch_size must contain temporal, height and width strides")
        object.__setattr__(self, "patch_size", tuple(self.patch_size))
        sizes = (self.in_channels, self.out_channels, self.text_dim, *self.patch_size,
                 self.num_attention_heads, self.attention_head_dim, self.freq_dim,
                 self.ffn_dim, self.num_layers, self.rope_max_seq_len)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Wan dimensions, patch sizes and layer count must be positive integers")
        if self.attention_head_dim % 2:
            raise ValueError("attention_head_dim must be even for rotary pairs")
        if self.qk_norm != "rms_norm_across_heads":
            raise ValueError("Wan2.1 requires qk_norm='rms_norm_across_heads'")
        if not isinstance(self.cross_attn_norm, bool):
            raise ValueError("cross_attn_norm must be a boolean")
        if not 0 < self.eps < math.inf:
            raise ValueError("eps must be finite and positive")

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def wan21(cls) -> "WanTransformerConfig":
        """Return the Wan2.1-T2V-1.3B architecture without allocating weights."""
        return cls(in_channels=16, out_channels=16, text_dim=4096, num_attention_heads=12,
                   attention_head_dim=128, freq_dim=256, ffn_dim=8960, num_layers=30)


class _RotaryEmbedding(nn.Module):
    """Build one grid of rotary factors for all video self-attention layers."""

    def __init__(self, head_dim: int, max_len: int):
        super().__init__()
        spatial = 2 * (head_dim // 6)
        widths = (head_dim - 2 * spatial, spatial, spatial)
        dtype = torch.float32 if torch.backends.mps.is_available() else torch.float64
        rates = [1.0 / 10000.0 ** (torch.arange(0, d, 2, dtype=dtype) / d) for d in widths]
        angles = torch.outer(torch.arange(max_len), torch.cat(rates))
        self.register_buffer("cos", angles.cos().float().repeat_interleave(2, dim=1), persistent=False)
        self.register_buffer("sin", angles.sin().float().repeat_interleave(2, dim=1), persistent=False)

        # v0.35.2 splits the expanded real channels into thirds. For example, a
        # 16-wide head builds bands of 8/4/4 channels but indexes them as 6/5/5.
        third = head_dim // 3
        self.splits = (head_dim - 2 * third, third, third)

    def forward(self, grid: tuple[int, int, int]) -> tuple[Tensor, Tensor]:
        frames, rows, cols = grid

        def expand(table: Tensor) -> Tensor:
            time, height, width = table.split(self.splits, dim=-1)
            factors = torch.cat((
                time[:frames, None, None].expand(*grid, -1),
                height[None, :rows, None].expand(*grid, -1),
                width[None, None, :cols].expand(*grid, -1),
            ), dim=-1)
            return factors.reshape(1, frames * rows * cols, 1, -1)

        return expand(self.cos)[..., ::2], expand(self.sin)[..., 1::2]


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    real, imag = x[..., ::2], x[..., 1::2]
    pairs = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return pairs.flatten(-2).to(x.dtype)


def _timestep_embedding(timestep: Tensor, dim: int) -> Tensor:
    """Use cosine first and a zero frequency shift, preserving any token axis."""
    half = dim // 2
    bands = torch.arange(half, device=timestep.device, dtype=torch.float32)
    rates = torch.exp(-math.log(10000.0) * bands / half)
    angles = timestep.float().unsqueeze(-1) * rates
    values = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return F.pad(values, (0, 1)) if dim % 2 else values


def _projection(in_dim: int, dim: int, activation: nn.Module) -> nn.Sequential:
    return nn.Sequential(OrderedDict(
        linear_1=nn.Linear(in_dim, dim),
        act=activation,
        linear_2=nn.Linear(dim, dim),
    ))


class _ConditionEmbedder(nn.Module):
    def __init__(self, config: WanTransformerConfig):
        super().__init__()
        dim = config.inner_dim
        self.freq_dim = config.freq_dim
        self.time_embedder = _projection(config.freq_dim, dim, nn.SiLU())
        self.time_proj = nn.Linear(dim, 6 * dim)
        self.text_embedder = _projection(config.text_dim, dim, nn.GELU(approximate="tanh"))

    def forward(self, timestep: Tensor, text: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        freqs = _timestep_embedding(timestep, self.freq_dim)
        time = self.time_embedder(freqs.to(self.time_embedder.linear_1.weight.dtype)).to(text.dtype)
        modulation = self.time_proj(F.silu(time)).unflatten(-1, (6, -1))
        return time, modulation, self.text_embedder(text)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, self.weight.shape, self.weight, self.eps)
        # PyTorch 2.2 and 2.3 lack the native RMSNorm operator.
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


class _Attention(nn.Module):
    """Normalize queries and keys across all heads before splitting them."""

    def __init__(self, config: WanTransformerConfig):
        super().__init__()
        dim = config.inner_dim
        self.heads = config.num_attention_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(0.0))
        self.norm_q = _RMSNorm(dim, config.eps)
        self.norm_k = _RMSNorm(dim, config.eps)

    def forward(self, x: Tensor, context: Tensor, rotary: tuple[Tensor, Tensor] | None = None) -> Tensor:
        shape = (self.heads, -1)
        q = self.norm_q(self.to_q(x)).unflatten(-1, shape)
        k = self.norm_k(self.to_k(context)).unflatten(-1, shape)
        v = self.to_v(context).unflatten(-1, shape)
        if rotary is not None:
            q, k = _rotate(q, *rotary), _rotate(k, *rotary)
        mixed = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.to_out(mixed.transpose(1, 2).flatten(2).to(q.dtype))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        # Keep the checkpoint's net.0.proj and net.2 parameter paths.
        expand = nn.Sequential(OrderedDict(
            proj=nn.Linear(dim, hidden_dim),
            act=nn.GELU(approximate="tanh"),
        ))
        self.net = nn.Sequential(expand, nn.Dropout(0.0), nn.Linear(hidden_dim, dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _CrossAttentionNorm(nn.LayerNorm):
    """Keep affine normalization in float32 even after a model dtype cast."""

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps)


class _Block(nn.Module):
    def __init__(self, config: WanTransformerConfig):
        super().__init__()
        dim = config.inner_dim
        self.norm1 = nn.LayerNorm(dim, eps=config.eps, elementwise_affine=False)
        self.attn1 = _Attention(config)
        self.attn2 = _Attention(config)
        self.norm2 = _CrossAttentionNorm(dim, eps=config.eps) if config.cross_attn_norm else nn.Identity()
        self.ffn = _FeedForward(dim, config.ffn_dim)
        self.norm3 = nn.LayerNorm(dim, eps=config.eps, elementwise_affine=False)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))

    def forward(self, x: Tensor, text: Tensor, modulation: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        # The token axis is a singleton for a per-video timestep.
        controls = self.scale_shift_table + modulation.float()
        shift, scale, gate, ff_shift, ff_scale, ff_gate = controls.unbind(-2)
        video = (self.norm1(x.float()) * (1 + scale) + shift).to(x.dtype)
        x = (x.float() + self.attn1(video, video, rotary) * gate).to(x.dtype)
        x = x + self.attn2(self.norm2(x.float()).to(x.dtype), text)
        features = (self.norm3(x.float()) * (1 + ff_scale) + ff_shift).to(x.dtype)
        return (x.float() + self.ffn(features).float() * ff_gate).to(x.dtype)


class WanTransformer3DModel(nn.Module):
    """Predict a latent video update from noisy latents, diffusion times and text."""

    def __init__(self, config: WanTransformerConfig):
        super().__init__()
        self.config = config
        dim = config.inner_dim
        self.rope = _RotaryEmbedding(config.attention_head_dim, config.rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(config.in_channels, dim, config.patch_size, stride=config.patch_size)
        self.condition_embedder = _ConditionEmbedder(config)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.num_layers))
        self.norm_out = nn.LayerNorm(dim, eps=config.eps, elementwise_affine=False)
        self.proj_out = nn.Linear(dim, math.prod(config.patch_size) * config.out_channels)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

    def _grid(self, video: Tensor, timestep: Tensor, text: Tensor) -> tuple[int, int, int]:
        cfg = self.config
        if video.ndim != 5 or video.size(1) != cfg.in_channels or not video.numel():
            raise ValueError(f"hidden_states must have shape (B, {cfg.in_channels}, T, H, W) with positive sizes")
        batch, _, frames, height, width = video.shape
        pt, ph, pw = cfg.patch_size
        if frames % pt or height % ph or width % pw:
            raise ValueError("Video dimensions must be divisible by patch_size")
        grid = (frames // pt, height // ph, width // pw)
        if max(grid) > cfg.rope_max_seq_len:
            raise ValueError("Each patch grid axis must fit within rope_max_seq_len")
        if text.ndim != 3 or text.size(0) != batch or not text.size(1) or text.size(2) != cfg.text_dim:
            raise ValueError(f"encoder_hidden_states must have shape ({batch}, L, {cfg.text_dim}) with L > 0")
        tokens = math.prod(grid)
        if timestep.shape not in ((batch,), (batch, tokens)):
            raise ValueError(f"timestep must have shape ({batch},) or ({batch}, {tokens})")
        return grid

    def forward(self, hidden_states: Tensor, timestep: Tensor, encoder_hidden_states: Tensor) -> Tensor:
        """Return a (B, out_channels, T, H, W) tensor for a complete latent patch grid.

        Supply video latents of shape (B, in_channels, T, H, W) and text features
        of shape (B, L, text_dim). Use timesteps of shape (B,) for one time per
        video or (B, N) for one per patch in time, row, column order.
        """
        grid = self._grid(hidden_states, timestep, encoder_hidden_states)
        rotary = self.rope(grid)
        x = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        if timestep.ndim == 1:
            timestep = timestep[:, None]
        time, modulation, text = self.condition_embedder(timestep, encoder_hidden_states)
        for block in self.blocks:
            x = block(x, text, modulation, rotary)

        shift, scale = (self.scale_shift_table + time.unsqueeze(-2)).unbind(-2)
        x = self.proj_out((self.norm_out(x.float()) * (1 + scale) + shift).to(x.dtype))
        # Each patch stores (local time, row, column, channel), with channels fastest.
        patches = x.reshape(x.size(0), *grid, *self.config.patch_size, self.config.out_channels)
        return patches.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            x.size(0), self.config.out_channels, *hidden_states.shape[2:]
        )
