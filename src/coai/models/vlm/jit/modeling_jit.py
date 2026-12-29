"""Just image Transformers for direct pixel prediction.

References:
    Li and He, Back to Basics, https://arxiv.org/abs/2511.13720
    https://github.com/LTH14/JiT

Unlike the average-flow interface, JiT uses t=0 for noise and t=1 for data.
The same backbone also exposes an explicit interval-conditioning path for
experiments with the separate MeanFlow and improved MeanFlow objectives.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....components.diffusion import TimeEmbedding, meanflow_loss, meanflow_sample
from ....modeling_utils import PreTrainedModel
from ....nn.layers import RMSNorm
from .configuration_jit import JiTConfig


def _angles(height, width, dim, device):
    """One frequency bank per spatial axis, two coordinates per rotation."""
    rows, cols = torch.meshgrid(torch.arange(height, device=device),
                                torch.arange(width, device=device), indexing="ij")
    frequencies = 10000 ** (-torch.arange(dim // 4, device=device).float() * (4 / dim))
    return torch.cat([axis.reshape(-1, 1) * frequencies for axis in (rows, cols)], -1)


def _rotate(x, angles):
    """Exclude prepended class tokens from spatial rotation."""
    n = angles.size(0)
    patch = x[:, :, -n:]
    a, b = patch[..., ::2], patch[..., 1::2]
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    rotated = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
    return torch.cat((x[:, :, :-n], rotated), dim=2)


class JiTBlock(nn.Module):
    """Adaptive residual gates, normalized Q/K, 2D RoPE and SwiGLU."""

    def __init__(self, config):
        super().__init__()
        d = config.dim
        self.heads = config.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.query_norm = RMSNorm(d // config.heads)
        self.key_norm = RMSNorm(d // config.heads)
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 6))
        self.gate = nn.Linear(d, 2 * config.hidden_dim, bias=False)
        self.down = nn.Linear(config.hidden_dim, d, bias=False)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition, angles):
        shift, scale, gate, shift2, scale2, gate2 = self.modulation(condition)[:, None].chunk(6, -1)
        b, n, _ = x.shape
        projected = self.qkv(self.norm1(x) * (1 + scale) + shift)
        q, k, v = projected.view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = _rotate(self.query_norm(q), angles), _rotate(self.key_norm(k), angles)
        # Explicit scores support forward-mode AD on both CPU and CUDA.
        scores = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
        weights = scores.float().softmax(-1).to(v.dtype)
        x = x + gate * self.out((weights @ v).transpose(1, 2).flatten(2))
        a, b = self.gate(self.norm2(x) * (1 + scale2) + shift2).chunk(2, -1)
        return x + gate2 * self.down(F.silu(a) * b)


class JiTModel(PreTrainedModel):
    """Tokenize through a low-rank projection and preserve the input grid."""

    config_class = JiTConfig

    def __init__(self, config):
        super().__init__(config)
        d, p = config.dim, config.patch_size
        self.patch = nn.Sequential(nn.Conv2d(config.channels, config.bottleneck, p, stride=p, bias=False),
                                   nn.Conv2d(config.bottleneck, d, 1))
        self.time = TimeEmbedding(d)
        self.interval = TimeEmbedding(d)
        self.labels = nn.Embedding(config.classes + 1, d)
        self.context = nn.Parameter(torch.randn(1, config.context_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(JiTBlock(config) for _ in range(config.layers))
        self.norm = RMSNorm(d)
        self.modulate = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 2))

    def forward(self, images, time, labels=None, *, start=None):
        cfg = self.config
        if images.ndim != 4 or not images.numel() or images.size(1) != cfg.channels:
            raise ValueError("Expected nonempty [B,C,H,W] images")
        b, _, h, w = images.shape
        if h % cfg.patch_size or w % cfg.patch_size or time.shape != (b,):
            raise ValueError("Expected complete patches and one time per image")
        if labels is None:
            labels = torch.full((b,), cfg.classes, device=images.device, dtype=torch.long)
        if labels.shape != (b,):
            raise ValueError("Provide one label per image")
        category = self.labels(labels)
        condition = self.time(time) + category
        if start is not None:
            condition = condition + self.interval(time - start)
        grid = self.patch(images)
        rows, cols = grid.shape[-2:]
        location = _angles(rows, cols, cfg.dim, images.device)
        position = torch.cat((location.cos(), location.sin()), -1)
        x = grid.flatten(2).transpose(1, 2) + position.to(grid.dtype)
        angles = _angles(rows, cols, cfg.dim // cfg.heads, images.device)
        for i, block in enumerate(self.blocks):
            if cfg.context_tokens and i == cfg.context_start:
                x = torch.cat((category[:, None] + self.context, x), 1)
            x = block(x, condition, angles)
        shift, scale = self.modulate(condition)[:, None].chunk(2, -1)
        return self.norm(x[:, -rows * cols:]) * (1 + scale) + shift


class JiTForImageGeneration(PreTrainedModel):
    """Direct clean-image regression trained through the velocity error."""

    config_class = JiTConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = JiTModel(config)
        self.pixels = nn.Linear(config.dim, config.channels * config.patch_size ** 2)
        nn.init.zeros_(self.pixels.weight)
        nn.init.zeros_(self.pixels.bias)

    def forward(self, images: Tensor, time: Tensor, labels=None, *, start=None):
        hidden = self.model(images, time, labels, start=start)
        b, c, h, w = images.shape
        p = self.config.patch_size
        patches = self.pixels(hidden).view(b, h // p, w // p, p, p, c)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape_as(images)

    def velocity(self, x, time, labels=None):
        """Convert pixel predictions to velocities using the same endpoint floor as training."""
        return (self(x, time, labels) - x) / (1 - time[:, None, None, None]).clamp_min(self.config.time_eps)

    def loss(self, clean, labels=None, *, time=None, noise=None, generator=None):
        b = clean.size(0)
        if time is None:
            time = (torch.randn(b, device=clean.device, generator=generator) * 0.8 - 0.8).sigmoid()
        if time.shape != (b,) or not ((time >= 0) & (time <= 1)).all():
            raise ValueError("Training times must lie in [0,1]")
        if noise is None:
            noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
            noise = noise * self.config.noise_scale
        if noise.shape != clean.shape:
            raise ValueError("Noise and data shapes must match")
        if self.training and labels is not None:
            drop = torch.rand(b, device=clean.device, generator=generator) < self.config.class_dropout
            labels = labels.masked_fill(drop, self.config.classes)
        # FP32 scheduler times must not promote low-precision patch inputs.
        time = time.to(device=clean.device, dtype=clean.dtype)
        t = time[:, None, None, None]
        x = t * clean + (1 - t) * noise
        target = (clean - x) / (1 - t).clamp_min(self.config.time_eps)
        return F.mse_loss(self.velocity(x, time, labels).float(), target.float())

    @torch.no_grad()
    def sample(self, noise, labels=None, *, steps=20, guidance=1.0, solver="heun"):
        """Use Euler on the final interval and optional Heun corrections before it."""
        if type(steps) is not int or steps < 1 or solver not in ("euler", "heun") or not 0 <= guidance < float("inf"):
            raise ValueError("Invalid solver options")

        def drift(x, t):
            times = x.new_full((x.size(0),), t)
            conditioned = self.velocity(x, times, labels)
            if labels is None or guidance == 1:
                return conditioned
            base = self.velocity(x, times)
            return base + guidance * (conditioned - base)

        x = noise
        for index in range(steps):
            velocity = drift(x, index / steps)
            if solver == "heun" and index + 1 < steps:
                future = drift(x + velocity / steps, (index + 1) / steps)
                velocity = (velocity + future) * 0.5
            x = x + velocity / steps
        return x

    def average_velocity(self, state, r, t, labels=None):
        """Separate parameterization for training average-velocity checkpoints."""
        return self(state, t, labels, start=r)

    def meanflow_loss(self, clean, labels=None, **options):
        return meanflow_loss(self.average_velocity, clean, labels=labels, **options)

    def meanflow_sample(self, noise, labels=None, **options):
        return meanflow_sample(self.average_velocity, noise, labels=labels, **options)
