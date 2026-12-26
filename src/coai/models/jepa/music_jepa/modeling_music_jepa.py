"""Music-JEPA for aligned log-mel spectrograms and piano performance controls.

Wang, Fang and LeCun, https://arxiv.org/abs/2607.22000, sections 3 and 4.1.
Reference modules: https://github.com/ZZWaang/music-jepa/tree/main/src/jepa
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from .configuration_music_jepa import MusicJEPAConfig


class MusicJEPAOutput(NamedTuple):
    loss: Tensor
    predictions: Tensor
    targets: Tensor
    time_mask: Tensor
    state_loss: Tensor
    action_loss: Tensor | None
    action_predictions: Tensor | None
    action_targets: Tensor | None


def _positions(rows, columns, dim):
    """Fixed 2D sine/cosine codes, frequency or pitch first, then time."""
    scale = 10000.0 ** (-torch.arange(dim // 4, dtype=torch.float64) / (dim // 4))
    time, column = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    angles = torch.stack((column, time), -1).unsqueeze(-1) * scale
    return torch.cat((angles.sin(), angles.cos()), -1).flatten(2).float()


def _initialize(module):
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv1d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
        nn.init.trunc_normal_(module.in_proj_weight, std=0.02)
        nn.init.zeros_(module.in_proj_bias)


class _Block(nn.Module):
    """Only the state predictor cross-attends to actions, in every block."""

    def __init__(self, config, conditional=False):
        super().__init__()
        d = config.dim
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, config.heads, batch_first=True)
        if conditional:
            self.query_norm = nn.LayerNorm(d)
            self.action_norm = nn.LayerNorm(d)
            self.cross = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.hidden_dim),
                                nn.GELU(), nn.Linear(config.hidden_dim, d))

    def forward(self, x, *, actions=None, blocked=None):
        q = self.norm(x)
        x = x + self.attn(q, q, q, attn_mask=blocked, need_weights=False)[0]
        if actions is not None:
            memory = self.action_norm(actions)
            x = x + self.cross(self.query_norm(x), memory, memory, need_weights=False)[0]
        return x + self.ff(x)


def _select(grid, rows):
    """Pack complete time rows in chronological order, then flatten columns."""
    return grid[rows].reshape(grid.size(0), -1, grid.size(-1))


class _Encoder(nn.Module):
    """Project time-frequency or time-pitch patches with segment-local positions."""

    def __init__(self, config, *, action):
        super().__init__()
        width = config.pitch_patch if action else config.mel_patch
        columns = config.action_columns if action else config.state_columns
        patch = (config.time_patch, width)
        self.pad = columns * width - (config.pitches if action else config.mel_bins)
        self.fill = 0.0 if action else config.spec_pad
        self.proj = nn.Conv2d(1, config.dim, patch, stride=patch)
        if action:
            self.pedal = nn.Conv1d(1, config.dim, config.time_patch, stride=config.time_patch)
        self.register_buffer("position", _positions(config.time_bins, columns, config.dim), persistent=False)
        depth = config.action_layers if action else config.layers
        self.blocks = nn.ModuleList(_Block(config) for _ in range(depth))
        self.norm = nn.LayerNorm(config.dim)
        self.apply(_initialize)

    def forward(self, data, pedal=None, *, rows=None):
        # Paired segments repeat the encoder positions and never attend across
        # the boundary. See the authors' components/encoders.py and layers/transformers.py.
        x = self.proj(F.pad(data.unsqueeze(1), (0, self.pad), value=self.fill))
        if pedal is not None:
            x = x + self.pedal(pedal.unsqueeze(1)).unsqueeze(-1)
        b, d, t, cols = x.shape
        length = self.position.size(0)
        x = x.permute(0, 2, 3, 1).reshape(-1, length, cols, d) + self.position
        blocked = None
        if rows is None:
            # Treat each entire segment as a separate batch element.
            x = x.flatten(1, 2)
        else:
            x = _select(x.reshape(b, t, cols, d), rows)
            segment = torch.arange(t, device=x.device) // length
            ids = segment.expand(b, -1)[rows].reshape(b, -1).repeat_interleave(cols, dim=1)
            blocked = (ids[:, :, None] != ids[:, None, :]).repeat_interleave(
                self.blocks[0].attn.num_heads, dim=0
            )
        for block in self.blocks:
            x = block(x, blocked=blocked)
        # The release applies affine ViT normalization, then parameter-free LN.
        return F.layer_norm(self.norm(x), (d,)).reshape(b, -1, d)


def _validate(config, frames, spectrogram=None, piano_roll=None, pedal=None):
    if (piano_roll is None) != (pedal is None):
        raise ValueError("Supply piano_roll and pedal together")
    if spectrogram is None and piano_roll is None:
        raise ValueError("Supply a spectrogram or piano controls")
    reference = spectrogram if spectrogram is not None else piano_roll
    for name, x, tail in (("spectrogram", spectrogram, (frames, config.mel_bins)),
                          ("piano_roll", piano_roll, (frames, config.pitches)),
                          ("pedal", pedal, (frames,))):
        if x is None:
            continue
        if not isinstance(x, Tensor) or not x.is_floating_point() or not x.numel() or x.shape[1:] != tail:
            raise ValueError(f"Expected floating {name} with shape [batch, {tail}]")
        if x.size(0) != reference.size(0) or x.device != reference.device or x.dtype != reference.dtype:
            raise ValueError("Inputs must share a batch size, device and dtype")


class MusicJEPAModel(PreTrainedModel):
    """Encode one segment of sound or controls into normalized patch sequences."""

    config_class = MusicJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        self.state_encoder = _Encoder(config, action=False)
        self.action_encoder = _Encoder(config, action=True)

    def forward(self, spectrogram):
        """Extract audio features from [B, frames, mel_bins]."""
        _validate(self.config, self.config.frames, spectrogram)
        return self.state_encoder(spectrogram)

    def encode_action(self, piano_roll, pedal):
        """Encode [B, frames, pitches] note velocities and [B, frames] sustain."""
        _validate(self.config, self.config.frames, piano_roll=piano_roll, pedal=pedal)
        return self.action_encoder(piano_roll, pedal)


class _Predictor(nn.Module):
    def __init__(self, config, *, conditional):
        super().__init__()
        columns = config.state_columns if conditional else config.action_columns
        d = config.dim
        self.register_buffer("position", _positions(2 * config.time_bins, columns, d), persistent=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(_Block(config, conditional) for _ in range(config.predictor_layers))
        # The released predictor wraps the ViT's final norm with a norm and projection.
        self.head = nn.Sequential(nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, d))
        self.apply(_initialize)

    def forward(self, context, mask, actions=None):
        pos = self.position.expand(context.size(0), -1, -1, -1)
        queries = self.mask_token + _select(pos, mask)
        x = torch.cat((context + _select(pos, ~mask), queries), dim=1)
        for block in self.blocks:
            x = block(x, actions=actions)
        return self.head(x[:, context.size(1):])


class MusicJEPAForPreTraining(PreTrainedModel):
    """Action-conditioned next-state regression with an optional action prior."""

    config_class = MusicJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = MusicJEPAModel(config)
        self.predictor = _Predictor(config, conditional=True)
        self.action_predictor = None
        teachers = {"state_encoder": deepcopy(self.model.state_encoder)}
        if config.action_prior != "none":
            self.action_predictor = _Predictor(config, conditional=False)
            if config.action_prior == "ema":
                teachers["action_encoder"] = deepcopy(self.model.action_encoder)
        self.teacher = nn.ModuleDict(teachers).requires_grad_(False).eval()
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=None):
        """Apply Eq. (4) once after a successful optimizer step."""
        rate = self.config.momentum if momentum is None else momentum
        if not 0 <= rate <= 1:
            raise ValueError("Expected momentum in [0, 1]")
        for name, teacher in self.teacher.items():
            online = getattr(self.model, name)
            for target, source in zip(teacher.parameters(), online.parameters(), strict=True):
                target.lerp_(source, 1 - rate)
        self.updates.add_(1)

    def _mask(self, x, time_mask, random_mask, generator):
        b, n = x.size(0), self.config.time_bins
        if time_mask is None:
            if random_mask:
                return torch.rand(b, 2 * n, device=x.device, generator=generator).argsort(1) < n
            return (torch.arange(2 * n, device=x.device) >= n).expand(b, -1)
        if (random_mask or not isinstance(time_mask, Tensor) or time_mask.dtype != torch.bool
                or time_mask.device != x.device or time_mask.shape != (b, 2 * n)):
            raise ValueError("Use either random_mask or an aligned boolean time_mask [B, 2*time_bins]")
        counts = time_mask.sum(1)
        if not 0 < counts[0] < 2 * n or not (counts == counts[0]).all():
            raise ValueError("Select equal, nonempty proper subsets of time rows")
        return time_mask

    @torch.no_grad()
    def _targets(self, encoder, data, rows, pedal=None):
        encoded = encoder(data, pedal)
        return _select(encoded.unflatten(1, (rows.size(1), -1)), rows)

    def forward(self, spectrogram, piano_roll, pedal, *, time_mask=None, random_mask=False, generator=None):
        """Train on two consecutive segments. True rows select audio targets and action conditions."""
        if spectrogram is None or piano_roll is None or pedal is None:
            raise ValueError("Training requires spectrogram, piano_roll and pedal")
        _validate(self.config, 2 * self.config.frames, spectrogram, piano_roll, pedal)
        mask = self._mask(spectrogram, time_mask, random_mask, generator)
        states = self.model.state_encoder(spectrogram, rows=~mask)
        actions = self.model.action_encoder(piano_roll, pedal, rows=mask)
        predictions = self.predictor(states, mask, actions)
        targets = self._targets(self.teacher.state_encoder, spectrogram, mask)
        loss = state_loss = F.mse_loss(predictions, targets)
        action_loss = action_predictions = action_targets = None
        if self.action_predictor is not None:
            # Algorithm 1 predicts next actions from previous actions. The optional
            # random ablation reverses this split to reuse the conditioning codes.
            # https://github.com/ZZWaang/music-jepa/blob/main/src/jepa/components/base_jepa.py
            prior_mask = ~mask if random_mask else mask
            context = actions if random_mask else self.model.action_encoder(piano_roll, pedal, rows=~mask)
            action_predictions = self.action_predictor(context, prior_mask)
            encoder = getattr(self.teacher, "action_encoder", self.model.action_encoder)
            action_targets = self._targets(encoder, piano_roll, prior_mask, pedal)
            action_loss = F.mse_loss(action_predictions, action_targets)
            loss = state_loss + self.config.prior_weight * action_loss
        return MusicJEPAOutput(loss, predictions, targets, mask, state_loss,
                               action_loss, action_predictions, action_targets)

    def loss(self, spectrogram, piano_roll, pedal, **options):
        return self(spectrogram, piano_roll, pedal, **options).loss

    def predict_next(self, spectrogram, next_piano_roll, next_pedal):
        """Predict sound latents from current sound and the next segment's controls."""
        if spectrogram is None or next_piano_roll is None or next_pedal is None:
            raise ValueError("Expected current sound and next controls")
        _validate(self.config, self.config.frames, spectrogram, next_piano_roll, next_pedal)
        states = self.model.state_encoder(spectrogram)
        actions = self.model.action_encoder(next_piano_roll, next_pedal)
        return self.predictor(states, self._mask(states, None, False, None), actions)

    def predict_action(self, piano_roll, pedal):
        """Predict next action latents from current controls alone."""
        if self.action_predictor is None:
            raise ValueError("An action prior is required")
        actions = self.model.encode_action(piano_roll, pedal)
        return self.action_predictor(actions, self._mask(actions, None, False, None))
