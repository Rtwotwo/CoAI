"""Image transformer operations shared by latent prediction and denoising."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def grid_positions(height: int, width: int, dim: int, reference: Tensor) -> Tensor:
    """Return row-major 2D sine and cosine coordinates without a class token."""
    if min(height, width, dim) < 1 or dim % 4:
        raise ValueError("Expected a positive grid and a dimension divisible by four")
    y, x = torch.meshgrid(
        torch.arange(height, device=reference.device),
        torch.arange(width, device=reference.device), indexing="ij",
    )
    bands = torch.arange(dim // 4, device=reference.device, dtype=torch.float32)
    rates = torch.exp(-math.log(10000.) * bands / (dim // 4))
    horizontal = x.flatten()[:, None] * rates
    vertical = y.flatten()[:, None] * rates
    return torch.cat((horizontal.sin(), horizontal.cos(), vertical.sin(), vertical.cos()), -1).to(reference.dtype)


class PatchProjection(nn.Module):
    """Project non-overlapping patches and preserve the original rectangular grid."""

    def __init__(self, channels: int, patch: int, dim: int):
        super().__init__()
        self.patch_size = patch
        self.projection = nn.Conv2d(channels, dim, kernel_size=patch, stride=patch)

    def grid(self, images: Tensor) -> tuple[int, int]:
        size = self.patch_size
        if (images.ndim != 4 or not images.numel() or images.size(1) != self.projection.in_channels
                or images.size(2) % size or images.size(3) % size):
            raise ValueError("Images must consist of complete patches with the configured channel count")
        return images.size(2) // size, images.size(3) // size

    def forward(self, images: Tensor) -> Tensor:
        h, w = self.grid(images)
        patches = self.projection(images).flatten(2).transpose(1, 2)
        return patches + grid_positions(h, w, patches.size(-1), patches)


class SpatialAttention(nn.Module):
    """Full self-attention over the supplied spatial tokens with fused QKV."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: Tensor) -> Tensor:
        qkv = self.qkv(tokens).unflatten(-1, (3, self.heads, -1))
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        mixed = F.scaled_dot_product_attention(query, key, value)
        return self.proj(mixed.transpose(1, 2).flatten(2))


class SpatialMLP(nn.Module):
    """Apply the same nonlinear expansion independently to each patch."""

    def __init__(self, dim: int, expansion: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, expansion)
        self.fc2 = nn.Linear(expansion, dim)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(hidden), approximate="tanh"))
