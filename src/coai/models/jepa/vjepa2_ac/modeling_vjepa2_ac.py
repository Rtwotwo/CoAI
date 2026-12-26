"""Action-conditioned V-JEPA 2 dynamics on frozen frame features.

https://arxiv.org/abs/2506.09985 (equations 2-4)
https://github.com/facebookresearch/vjepa2/blob/main/src/models/ac_predictor.py
https://github.com/facebookresearch/vjepa2/blob/main/src/models/utils/modules.py
https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_droid/train.py
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from .configuration_vjepa2_ac import VJEPA2ACConfig


class VJEPA2ACOutput(NamedTuple):
    """Report both objectives and their time-aligned feature sequences."""

    loss: Tensor
    predictions: Tensor
    targets: Tensor
    rollout_predictions: Tensor
    teacher_forcing_loss: Tensor
    rollout_loss: Tensor

    @property
    def next_state(self) -> Tensor:
        """Teacher-forced patch predictions for JEPAHarness diagnostics."""
        return self.predictions

    @property
    def target_state(self) -> Tensor:
        return self.targets


def _layout(config: VJEPA2ACConfig, steps: int, tokens: Tensor):
    """Build one block-causal SDPA mask and the three rotary axes for all layers."""
    height, width = config.grid_height, config.grid_width
    conditions = 3 if config.use_extrinsics else 2
    block = conditions + config.patches
    ids = torch.arange(steps * block, device=tokens.device)
    time = ids // block
    visible = time[:, None] >= time[None, :]

    # Giving every control token zero spatial phase leaves only its time rotation.
    patch = (ids % block - conditions).clamp_min(0)
    row = patch // width
    column = (patch % width) * (height / width)
    coords = torch.stack((time, row, column), dim=-1)
    pairs = (config.predictor_dim // config.predictor_heads) // 6
    exponents = torch.arange(pairs, device=tokens.device, dtype=tokens.dtype) / pairs
    angles = coords.unsqueeze(-1) * (1.0 / 10000 ** exponents)
    # Meta's checkpoint repeats each axis's frequency vector as a whole.
    # Interleaving individual frequencies here would change the learned mapping.
    angles = angles.repeat(1, 1, 2).flatten(1)
    return visible, angles.cos().to(tokens.dtype), angles.sin().to(tokens.dtype)


def _rotate(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """Rotate adjacent channel pairs and preserve the unused tail of each head."""
    width = cosine.size(-1)
    part = x[..., :width]
    even, odd = part.unflatten(-1, (-1, 2)).unbind(-1)
    perpendicular = torch.stack((-odd, even), dim=-1).flatten(-2)
    rotated = part * cosine + perpendicular * sine
    return torch.cat((rotated, x[..., width:]), dim=-1)


class _ACAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, visible: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        values = F.scaled_dot_product_attention(
            _rotate(q, cosine, sine), _rotate(k, cosine, sine), v, attn_mask=visible
        )
        return self.proj(values.transpose(1, 2).flatten(2))


class _MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _ACBlock(nn.Module):
    def __init__(self, config: VJEPA2ACConfig):
        super().__init__()
        dim = config.predictor_dim
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _ACAttention(dim, config.predictor_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _MLP(dim)

    def forward(self, x: Tensor, visible: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), visible, cosine, sine)
        return x + self.mlp(self.norm2(x))


class VJEPA2ACModel(PreTrainedModel):
    """Predict next-frame patches with frame-causal attention over actions, states and vision."""

    config_class = VJEPA2ACConfig

    def __init__(self, config: VJEPA2ACConfig):
        super().__init__(config)
        width = config.predictor_dim
        self.predictor_embed = nn.Linear(config.dim, width)
        self.action_encoder = nn.Linear(config.action_dim, width)
        self.state_encoder = nn.Linear(config.action_dim, width)
        # This projection is present even in the released camera-free state dict.
        self.extrinsics_encoder = nn.Linear(config.action_dim - 1, width)
        self.predictor_blocks = nn.ModuleList(_ACBlock(config) for _ in range(config.predictor_layers))
        self.predictor_norm = nn.LayerNorm(width, eps=1e-6)
        self.predictor_proj = nn.Linear(width, config.dim)
        with torch.no_grad():
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    # Match Meta's inverse CDF sampler even on PyTorch versions
                    # using rejection sampling. Bounds +/-2 are 100 std away.
                    # https://github.com/facebookresearch/vjepa2/blob/main/src/utils/tensors.py
                    layer.weight.uniform_(-1, 1).erfinv_().mul_(0.02 * math.sqrt(2)).clamp_(-2, 2)
                    nn.init.zeros_(layer.bias)
            for index, block in enumerate(self.predictor_blocks, start=1):
                block.attn.proj.weight.div_(math.sqrt(2 * index))
                block.mlp.fc2.weight.div_(math.sqrt(2 * index))

    def _check_conditions(self, actions, states, extrinsics, batch, steps, device, *, training_clip=False):
        width = self.config.action_dim
        frames = steps + int(training_clip)
        expected = [("actions", actions, steps, width), ("states", states, frames, width)]
        if self.config.use_extrinsics:
            expected.append(("extrinsics", extrinsics, frames, width - 1))
        elif extrinsics is not None:
            raise ValueError("Enable use_extrinsics to supply camera poses")
        for name, value, count, channels in expected:
            shape = (batch, count, channels)
            if (not isinstance(value, Tensor) or value.shape != shape
                    or not value.is_floating_point() or value.device != device):
                raise ValueError(f"Expected floating {name} of shape {shape} on {device}")

    def _check_latents(self, latents: Tensor):
        if (latents.ndim != 4 or latents.shape[2:] != (self.config.patches, self.config.dim)
                or not latents.numel() or not latents.is_floating_point()):
            raise ValueError("Expected nonempty floating latents [B,T,patches,dim]")

    def _predict(self, latents, actions, states, extrinsics):
        controls = [self.action_encoder(actions), self.state_encoder(states)]
        if self.config.use_extrinsics:
            controls.append(self.extrinsics_encoder(extrinsics))
        tokens = torch.cat((torch.stack(controls, dim=2), self.predictor_embed(latents)), dim=2)
        layout = _layout(self.config, latents.size(1), tokens)
        hidden = tokens.flatten(1, 2)
        for block in self.predictor_blocks:
            hidden = block(hidden, *layout)
        patches = hidden.view_as(tokens)[:, :, len(controls):]
        return self.predictor_proj(self.predictor_norm(patches))

    def predict(self, latents: Tensor, actions: Tensor, states: Tensor, extrinsics=None) -> Tensor:
        """Apply the raw predictor to aligned [B,T,P,D] or Meta-style [B,T*P,D] features."""
        flat = latents.ndim == 3
        if flat:
            if latents.size(1) % self.config.patches:
                raise ValueError("Flattened latents must contain complete frames")
            latents = latents.unflatten(1, (-1, self.config.patches))
        self._check_latents(latents)
        self._check_conditions(actions, states, extrinsics, *latents.shape[:2], latents.device)
        predicted = self._predict(latents, actions, states, extrinsics)
        return predicted.flatten(1, 2) if flat else predicted

    def _normalize(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, (self.config.dim,)) if self.config.normalize_reps else x

    def _unroll(self, start, actions, states, extrinsics, steps, first=None):
        # Keep the whole history and the gradient through each recurrent input.
        history = start if first is None else torch.cat((start, first), dim=1)
        for length in range(history.size(1), steps + 1):
            camera = None if extrinsics is None else extrinsics[:, :length]
            predicted = self._predict(history, actions[:, :length], states[:, :length], camera)
            history = torch.cat((history, self._normalize(predicted[:, -1:])), dim=1)
        return history[:, 1:]

    def rollout(self, start: Tensor, actions: Tensor, states: Tensor, extrinsics=None) -> Tensor:
        """Roll out [B,H,P,D] from [B,P,D] and H supplied actions and robot states."""
        if start.ndim != 3 or actions.ndim != 3 or not actions.size(1):
            raise ValueError("Supply start [B,P,D] and a nonempty action sequence [B,H,A]")
        self._check_latents(start[:, None])
        steps = actions.size(1)
        self._check_conditions(actions, states, extrinsics, start.size(0), steps, start.device)
        return self._unroll(self._normalize(start[:, None]), actions, states, extrinsics, steps)

    def plan(self, start: Tensor, goal: Tensor, states: Tensor, **options):
        """Plan from frozen frame features using the offline CEM search.

        Supply a source state for each step or an initial state and a
        candidate-wise motion model. No external actions are performed.
        See https://arxiv.org/abs/2506.09985 for the energy objective.
        """
        from .planning import plan_vjepa2_ac

        return plan_vjepa2_ac(self, start, goal, states, **options)

    def forward(self, latents: Tensor, actions: Tensor, states: Tensor, extrinsics=None,
                *, generator=None) -> VJEPA2ACOutput:
        """Train on T frames with T states and T-1 actions. The harness RNG is unused."""
        self._check_latents(latents)
        steps = latents.size(1) - 1
        if steps < 1:
            raise ValueError("Training requires at least two frames")
        self._check_conditions(actions, states, extrinsics, latents.size(0), steps, latents.device,
                               training_clip=True)
        features = self._normalize(latents.detach())
        targets = features[:, 1:]
        camera = None if extrinsics is None else extrinsics[:, :-1]
        predictions = self._normalize(self._predict(features[:, :-1], actions, states[:, :-1], camera))

        # train.py reuses the first causal output and scores every rollout step.
        horizon = min(steps, self.config.auto_steps)
        rollout = self._unroll(features[:, :1], actions, states, camera, horizon, predictions[:, :1])
        exponent = self.config.loss_exp
        teacher_loss = (predictions - targets).abs().pow(exponent).mean() / exponent
        rollout_loss = (rollout - targets[:, :horizon]).abs().pow(exponent).mean() / exponent
        return VJEPA2ACOutput(teacher_loss + rollout_loss, predictions, targets, rollout,
                             teacher_loss, rollout_loss)

    def loss(self, latents: Tensor, actions: Tensor, states: Tensor, extrinsics=None, *, generator=None) -> Tensor:
        """Sum the independently averaged teacher-forcing and rollout losses."""
        return self(latents, actions, states, extrinsics, generator=generator).loss
