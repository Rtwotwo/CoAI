"""Image diffusion transformer with adaptive normalization and velocity prediction."""
# Denoising diffusion reference: https://arxiv.org/abs/2006.11239

import math

import torch
from torch import Tensor, nn

from ...nn import FeedForward, MultiHeadAttention
from ...models.sequence_modeling.encoder import EncoderConfig
from ..vision import PatchEmbedding


class TimeEmbedding(nn.Module):
    """Embed continuous noise levels using fixed sinusoids and a learned projection."""

    def __init__(self, dim: int, frequencies: int = 128):
        super().__init__()
        if frequencies < 1:
            raise ValueError("At least one frequency is required")
        self.register_buffer("bands", torch.arange(frequencies), persistent=False)
        self.project = nn.Sequential(
            nn.Linear(2 * frequencies, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, time: Tensor) -> Tensor:
        """Map [batch] normalized times to [batch, dim]."""
        rates = torch.exp(-math.log(10000) * self.bands.float() / self.bands.numel())
        phases = 1000 * time.float()[:, None] * rates
        features = torch.cat((phases.cos(), phases.sin()), -1)
        return self.project(features.to(self.project[0].weight.dtype))


class AdaptiveBlock(nn.Module):
    """Condition both residual branches with zero-initialized shift, scale and gates."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.norm = nn.LayerNorm(config.dim, elementwise_affine=False, eps=1e-6)
        self.attention = MultiHeadAttention(config.dim, config.heads)
        self.ffn = FeedForward(config.dim, config.hidden_dim, config.activation)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, 6 * config.dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, states: Tensor, condition: Tensor) -> Tensor:
        """Start from an identity block and learn when to enable residual paths."""
        shift, scale, gate, offset, gain, weight = self.modulation(condition).unsqueeze(1).chunk(6, -1)
        states = states + gate * self.attention(self.norm(states) * (1 + scale) + shift)
        return states + weight * self.ffn(self.norm(states) * (1 + gain) + offset)


class DiffusionTransformer(nn.Module):
    """Fixed-resolution patch transformer predicting a cosine-path velocity field."""

    def __init__(
        self, config: EncoderConfig, image_size: int, patch_size: int, channels: int = 4,
        classes: int | None = None,
    ):
        super().__init__()
        self.patch = PatchEmbedding(channels, config.dim, patch_size)
        if image_size < patch_size or image_size % patch_size:
            raise ValueError("Expected an integer patch grid")
        self.image_size, self.channels = image_size, channels
        self.position = nn.Parameter(torch.randn(1, (image_size // patch_size) ** 2, config.dim) * 0.02)
        self.time = TimeEmbedding(config.dim)
        self.labels = nn.Embedding(classes, config.dim) if classes is not None else None
        self.blocks = nn.ModuleList(AdaptiveBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, config.dim * 2))
        self.output = nn.Linear(config.dim, channels * patch_size ** 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, images: Tensor, time: Tensor, labels: Tensor | None = None) -> Tensor:
        """Predict a velocity tensor with the same shape as the noisy image batch."""
        if images.shape[1:] != (self.channels, self.image_size, self.image_size):
            raise ValueError("Incorrect channel count or image resolution")
        if time.shape != (images.size(0),):
            raise ValueError("Expected one noise level per image")
        condition = self.time(time)
        if self.labels is not None:
            if labels is None or labels.shape != time.shape:
                raise ValueError("Expected one class index per image")
            condition = condition + self.labels(labels)
        elif labels is not None:
            raise ValueError("Labels require a conditional model")
        states = self.patch(images) + self.position
        for block in self.blocks:
            states = block(states, condition)
        shift, scale = self.modulation(condition).unsqueeze(1).chunk(2, -1)
        patches = self.output(self.norm(states) * (1 + scale) + shift)
        width = self.patch.patch_size
        side = self.image_size // width
        tiles = patches.reshape(images.size(0), side, side, width, width, self.channels)
        return tiles.permute(0, 5, 1, 3, 2, 4).reshape_as(images)

    def loss(self, clean: Tensor, time: Tensor, labels: Tensor | None = None) -> Tensor:
        """Interpolate clean data and Gaussian noise along a quarter circle."""
        if (time < 0).any() or (time > 1).any():
            raise ValueError("Normalized times must lie in [0, 1]")
        noise = torch.randn_like(clean)
        angle = time.float()[:, None, None, None] * (math.pi / 2)
        signal, corruption = angle.cos(), angle.sin()
        noisy = signal * clean + corruption * noise
        target = signal * noise - corruption * clean
        estimate = self(noisy.to(clean.dtype), time, labels)
        return nn.functional.mse_loss(estimate.float(), target.float())

    @torch.no_grad()
    def sample(self, noise: Tensor, steps: int, labels: Tensor | None = None) -> Tensor:
        """Rotate toward the clean endpoint using deterministic velocity estimates."""
        if steps < 1:
            raise ValueError("At least one reverse step is required")
        state = noise
        delta = math.pi / (2 * steps)
        for index in range(steps, 0, -1):
            time = torch.full((state.size(0),), index / steps, device=state.device)
            velocity = self(state, time, labels)
            state = state * math.cos(delta) - velocity * math.sin(delta)
        return state
