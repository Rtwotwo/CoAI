"""Teacher-free visual dynamics with causal action conditioning.

References
----------
https://arxiv.org/abs/2603.19312
https://github.com/lucas-maes/le-wm

The online encoder supplies both sides of the prediction objective. There
is no stop-gradient teacher or pixel reconstruction head. This module uses
the training objective and latent rollout interface independently of a
particular simulator, data loader or action normalization convention.
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....losses import sigreg
from ....modeling_utils import PreTrainedModel
from .configuration_lewm import LeWMConfig


class LeWMOutput(NamedTuple):
    """Predictions at index i target states at index i + 1."""

    loss: Tensor
    prediction_loss: Tensor
    regularizer: Tensor
    states: Tensor
    predictions: Tensor


class Projection(nn.Module):
    """Normalize across independent samples while keeping time steps separate."""

    def __init__(self, width: int, hidden: int, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.BatchNorm1d(hidden),
                                 nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            if x.size(0) < 2:
                raise ValueError("Training a BatchNorm projector requires at least two trajectories")
            # Pooling future frames into the batch would leak information
            # across the causal boundary even with a perfect attention mask.
            return torch.stack([self.net(frame) for frame in x.unbind(1)], dim=1)
        return self.net(x.flatten(0, 1)).unflatten(0, x.shape[:2])


class VisualEncoder(nn.Module):
    """Encode frames independently with a learned CLS token and patch positions."""

    def __init__(self, config: LeWMConfig):
        super().__init__()
        self.config = config
        p, d = config.patch_size, config.dim
        self.patch = nn.Conv2d(config.channels, d, p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.positions = nn.Parameter(torch.empty(1, 1 + (config.image_size // p) ** 2, d))
        nn.init.trunc_normal_(self.positions, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(d, config.encoder_heads, 4 * d, dropout=0.,
                                       batch_first=True, norm_first=True, activation="gelu")
            for _ in range(config.encoder_layers)
        )
        self.norm = nn.LayerNorm(d)
        self.projection = Projection(d, config.projection_dim, d)

    def forward(self, frames: Tensor) -> Tensor:
        c = self.config
        if (frames.ndim != 5 or not frames.numel() or not frames.is_floating_point()
                or frames.shape[2:] != (c.channels, c.image_size, c.image_size)):
            raise ValueError("Expected nonempty floating-point [B,T,C,H,W] frames at the configured size")
        x = self.patch(frames.flatten(0, 1)).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(x.size(0), -1, -1), x), 1) + self.positions
        for block in self.blocks:
            x = block(x)
        return self.projection(self.norm(x[:, 0]).unflatten(0, frames.shape[:2]))


class ActionBlock(nn.Module):
    """Per-transition AdaLN-Zero modulation and a causal temporal read."""

    def __init__(self, config: LeWMConfig):
        super().__init__()
        d = config.predictor_dim
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.attention_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(d, config.predictor_heads, dropout=config.dropout,
                                               batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(config.dropout),
                                 nn.Linear(4 * d, d), nn.Dropout(config.dropout))

    def forward(self, x: Tensor, actions: Tensor, blocked: Tensor) -> Tensor:
        shift, scale, gate, offset, gain, residual = self.modulation(actions).chunk(6, -1)
        query = self.attention_norm(x) * (1 + scale) + shift
        update, _ = self.attention(query, query, query, attn_mask=blocked, need_weights=False)
        x = x + gate * update
        return x + residual * self.mlp(self.mlp_norm(x) * (1 + gain) + offset)


class LeWMModel(PreTrainedModel):
    """Predict a sequence under teacher forcing or roll out from an initial state."""

    config_class = LeWMConfig

    def __init__(self, config: LeWMConfig):
        super().__init__(config)
        d = config.predictor_dim
        self.encoder = VisualEncoder(config)
        self.input = nn.Linear(config.dim, d)
        self.action = nn.Sequential(nn.Linear(config.action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.positions = nn.Parameter(torch.randn(1, config.history, d) * 0.02)
        self.blocks = nn.ModuleList(ActionBlock(config) for _ in range(config.predictor_layers))
        self.norm = nn.LayerNorm(d)
        self.projector = Projection(d, config.projection_dim, config.dim)

    def predict(self, states: Tensor, actions: Tensor) -> Tensor:
        """Compute all one-step predictions for a window of at most H transitions."""
        if (states.ndim != 3 or states.size(-1) != self.config.dim or not states.numel()
                or states.size(1) > self.config.history):
            raise ValueError("Expected a latent window [B,T,D] with 1 <= T <= history")
        if actions.shape != (*states.shape[:2], self.config.action_dim) or not actions.is_floating_point():
            raise ValueError("Each state needs its own floating-point action")
        t = states.size(1)
        blocked = torch.ones(t, t, device=states.device, dtype=torch.bool).triu(1)
        hidden = self.input(states) + self.positions[:, :t]
        condition = self.action(actions)
        for block in self.blocks:
            hidden = block(hidden, condition, blocked)
        return self.projector(self.norm(hidden))

    def forward(self, frames: Tensor, actions: Tensor, *, generator=None) -> LeWMOutput:
        """Train on T + 1 observations and T actions with joint encoder gradients."""
        if frames.ndim != 5 or not 2 <= frames.size(1) <= self.config.history + 1:
            raise ValueError("Expected a history window followed by a target frame")
        if actions.shape != (frames.size(0), frames.size(1) - 1, self.config.action_dim):
            raise ValueError("The action count must equal the number of transitions")
        states = self.encoder(frames)
        prediction = self.predict(states[:, :-1], actions)
        error = F.mse_loss(prediction.float(), states[:, 1:].float())
        # Each time index defines its own batch population. Reduce after the test.
        penalty = sigreg(
            states.transpose(0, 1), self.config.projections, generator=generator,
            backend=self.config.sigreg_backend, quadrature=self.config.sigreg_quadrature,
            chunk_size=self.config.sigreg_chunk_size,
        ).mean()
        return LeWMOutput(error + self.config.sigreg_weight * penalty, error, penalty, states, prediction)

    def loss(self, frames: Tensor, actions: Tensor, **kwargs) -> Tensor:
        return self(frames, actions, **kwargs).loss

    def rollout(self, start: Tensor, actions: Tensor) -> Tensor:
        """Return [B,T,D] predicted states, retaining gradients for trajectory optimization."""
        if start.ndim != 2 or start.size(-1) != self.config.dim or actions.ndim != 3:
            raise ValueError("Supply initial latents [B,D] and action plans [B,T,A]")
        if actions.shape != (start.size(0), actions.size(1), self.config.action_dim) or not actions.numel():
            raise ValueError("Invalid action batch, horizon or width")
        history, output = start[:, None], []
        for i in range(actions.size(1)):
            segment = actions[:, i + 1 - history.size(1):i + 1]
            state = self.predict(history, segment)[:, -1:]
            output.append(state)
            history = torch.cat((history, state), 1)[:, -self.config.history:]
        return torch.cat(output, dim=1)
