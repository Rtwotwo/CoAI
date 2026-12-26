"""Windowed Qwen2.5-VL vision encoder for preprocessed, merge-ordered patches.

https://arxiv.org/abs/2502.13923
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ...language.qwen2 import Qwen2RMSNorm
from ..qwen3_vl.position import read_grid
from ..qwen3_vl.vision import Qwen3VLVisionAttention
from .configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig


class PatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel, stride=kernel, bias=False)

    def forward(self, pixels):
        patches = pixels.to(self.proj.weight.dtype).view(-1, *self.proj.weight.shape[1:])
        return self.proj(patches).flatten(1)


class PatchMerger(nn.Module):
    """Normalize each patch before joining the neighbors of a merge cell."""

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size * config.spatial_merge_size ** 2
        self.ln_q = Qwen2RMSNorm(config.hidden_size, 1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, config.out_hidden_size))

    def forward(self, patches):
        return self.mlp(self.ln_q(patches).reshape(-1, self.mlp[0].in_features))


class VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, inner = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(dim, inner)
        self.up_proj = nn.Linear(dim, inner)
        self.down_proj = nn.Linear(inner, dim)
        self.activation = nn.SiLU() if config.hidden_act == "silu" else nn.GELU()

    def forward(self, x):
        return self.down_proj(self.up_proj(x) * self.activation(self.gate_proj(x)))


class VisionBlock(nn.Module):
    def __init__(self, config, backend):
        super().__init__()
        self.norm1 = Qwen2RMSNorm(config.hidden_size, 1e-6)
        self.norm2 = Qwen2RMSNorm(config.hidden_size, 1e-6)
        # The packed QKV kernel takes arbitrary independent segment lengths.
        # Here each segment is either a spatial window or a temporal slice.
        self.attn = Qwen3VLVisionAttention(config, backend)
        self.mlp = VisionMLP(config)

    def forward(self, patches, phases, lengths):
        patches = patches + self.attn(self.norm1(patches), phases, lengths)
        return patches + self.mlp(self.norm2(patches))


def _layout(grids, config, device):
    """Sort whole cells by window, keeping edges ragged and frames contiguous.

    Pixel rows already group patches by cell. Compute patch coordinates in
    the sorted order directly, preserving the local raster inside each cell.
    """
    merge = config.spatial_merge_size
    side = config.window_size // (config.patch_size * merge)
    within = torch.arange(merge ** 2, device=device)
    local = torch.stack((within // merge, within % merge), dim=-1)
    order, coordinates, windows, frames = [], [], [], []
    offset = 0
    for t, h, w in grids:
        rows, cols = h // merge, w // merge
        cells = torch.arange(rows * cols, device=device)
        y, x = cells // cols, cells % cols
        group = (y // side) * ((cols + side - 1) // side) + x // side
        permutation = group.argsort(stable=True)
        origin = torch.stack((y, x), dim=-1)[permutation] * merge
        coords = origin[:, None, :] + local
        coordinates.append(coords.flatten(0, 1).repeat(t, 1))
        starts = offset + torch.arange(t, device=device) * len(cells)
        order.append((starts[:, None] + permutation).flatten())
        offset += t * len(cells)
        windows.extend([
            min(side, rows - i) * min(side, cols - j) * merge ** 2
            for i in range(0, rows, side) for j in range(0, cols, side)
        ] * t)
        frames.extend([h * w] * t)

    pairs = config.hidden_size // config.num_heads // 4
    powers = torch.arange(pairs, dtype=torch.float32, device=device) / pairs
    angles = torch.cat(coordinates).float().unsqueeze(-1) * (1. / (10000. ** powers))
    phase = angles.flatten(1).repeat(1, 2)
    return torch.cat(order), (phase.cos(), phase.sin()), tuple(windows), tuple(frames)


class Qwen2_5_VLVisionModel(nn.Module):
    """Return one language-width vector per merged cell in original prompt order."""

    def __init__(self, config: Qwen2_5_VLVisionConfig, *, backend="sdpa", checkpointing=False):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = checkpointing
        self.patch_embed = PatchEmbed(config)
        self.blocks = nn.ModuleList(VisionBlock(config, backend) for _ in range(config.depth))
        self.merger = PatchMerger(config)

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tensor:
        config = self.config
        grids = read_grid(grid_thw, config.spatial_merge_size, image=False)
        count = sum(t * h * w for t, h, w in grids)
        if (not grids or pixel_values.shape != (count, config.patch_width)
                or pixel_values.device != self.patch_embed.proj.weight.device
                or not pixel_values.is_floating_point()):
            raise ValueError("Packed pixels must match the grid, patch width and vision device")
        order, phases, windows, frames = _layout(grids, config, pixel_values.device)
        patches = self.patch_embed(pixel_values)
        cells = patches.view(-1, config.spatial_merge_size ** 2, config.hidden_size)
        patches = cells.index_select(0, order).flatten(0, 1)
        for i, block in enumerate(self.blocks):
            lengths = frames if i in config.fullatt_block_indexes else windows
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                patches = checkpoint(block, patches, phases, lengths, use_reentrant=False)
            else:
                patches = block(patches, phases, lengths)
        return self.merger(patches).index_select(0, order.argsort())
