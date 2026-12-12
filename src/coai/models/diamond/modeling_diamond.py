"""Action-conditioned diffusion and recurrent control for small pixel environments.

This module follows the data path of a DIAMOND-style agent. A training example
contains T actions and T+1 frames. At transition t, the context ends at x[t],
the policy selects a[t], and the image generator predicts x[t+1]. The outcome
network sees both frames and the action. The policy only sees the current frame
and its own recurrent memory. A terminal frame is a real training target.

The convolutional EDM path follows the decomposition in Alonso et al.,
https://arxiv.org/abs/2405.12399. The patch transformer, flow target and
discrete planning interface are CoAI extensions. Weights use CoAI layouts.

Reading order:
    1. Input validation, replay segments and state records.
    2. Conditioning, multiscale U-Net and rotary patch transformer.
    3. Paired training objectives and their matching integration rules.
    4. Outcome and actor-critic recurrences.
    5. World fitting, state transitions and imagined control.
    6. Open-loop evaluation and discrete action planning.
"""

from dataclasses import dataclass
import math
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...modeling_utils import PreTrainedModel
from .configuration_diamond import DiamondConfig


# ---------------------------------------------------------------------------
# Replay and inference contracts
# ---------------------------------------------------------------------------


def normalize_pixels(pixels: Tensor) -> Tensor:
    """Convert unsigned sensor data to model units without mutating replay.

    Floating-point data must already use [-1, 1]. Silently rescaling arbitrary
    floating tensors obscures accidental repeated preprocessing.
    """
    if pixels.dtype == torch.uint8:
        return pixels.float().div(127.5).sub(1)
    if not pixels.is_floating_point():
        raise TypeError("Expected uint8 or normalized floating pixels")
    if not pixels.isfinite().all() or (pixels.abs() > 1.00001).any():
        raise ValueError("Pixels must be finite and lie in [-1, 1]")
    return pixels.float()


def quantize_pixels(pixels: Tensor) -> Tensor:
    """Map a continuous prediction to the nearest 8-bit sensor level."""
    return ((pixels.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def _check_actions(actions: Tensor, shape: tuple[int, ...], count: int) -> None:
    if actions.shape != shape or actions.dtype != torch.long:
        raise ValueError(f"Expected int64 actions with shape {shape}")
    if ((actions < 0) | (actions >= count)).any():
        raise ValueError("Action outside the configured discrete vocabulary")


def _check_frames(frames: Tensor, config: DiamondConfig) -> None:
    if frames.ndim != 5 or not frames.numel() or frames.size(2) != config.channels:
        raise ValueError("Expected nonempty frames [batch, time, channels, height, width]")
    if min(frames.shape[-2:]) < 2:
        raise ValueError("Spatial dimensions must be at least two")


def _same_device(reference: Tensor, *others: Tensor) -> None:
    if any(item.device != reference.device for item in others):
        raise ValueError("All tensors for a transition must share one device")


def _sample_normal(shape, source: Tensor, generator: torch.Generator | None) -> Tensor:
    """Keep stochastic schedule arithmetic in FP32 even for reduced precision weights."""
    return torch.randn(shape, device=source.device, dtype=torch.float32, generator=generator)


def _choose(active: Tensor, new: Tensor, old: Tensor) -> Tensor:
    """Update only rows whose trajectories have not already ended."""
    broadcast = active.reshape(-1, *([1] * (new.ndim - 1)))
    return torch.where(broadcast, new, old)


def _sample_classes(logits: Tensor, generator: torch.Generator | None) -> Tensor:
    probabilities = logits.float().softmax(-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


@dataclass(frozen=True)
class DiamondBatch:
    """One episode segment per row, with optional trailing padding.

    The last valid action may terminate the episode or hit a time limit.
    Both boundaries stop the segment. Only termination is a positive label
    for the learned end predictor. Invalid cells are sanitized before use.
    """

    frames: Tensor
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor | None = None
    valid: Tensor | None = None

    def to(self, device: torch.device | str) -> "DiamondBatch":
        """Move all columns without changing the storage format of the frames."""
        return DiamondBatch(
            self.frames.to(device),
            self.actions.to(device),
            self.rewards.to(device),
            self.terminated.to(device),
            None if self.truncated is None else self.truncated.to(device),
            None if self.valid is None else self.valid.to(device),
        )

    def prepare(self, config: DiamondConfig) -> "DiamondBatch":
        """Validate temporal alignment and remove arbitrary padding values."""
        _check_frames(self.frames, config)
        batch, length = self.frames.shape[:2]
        shape = (batch, length - 1)
        if length <= config.history:
            raise ValueError("Each row needs history frames and at least one prediction target")
        if self.actions.shape != shape or self.actions.dtype != torch.long:
            raise ValueError("Each action must connect a frame to its successor")
        if self.rewards.shape != shape or self.rewards.is_complex():
            raise ValueError("Expected one scalar reward per transition")
        if self.terminated.shape != shape or self.terminated.dtype != torch.bool:
            raise ValueError("Expected boolean termination flags per transition")
        truncated = self.truncated
        if truncated is None:
            truncated = torch.zeros_like(self.terminated)
        valid = self.valid
        if valid is None:
            valid = torch.ones_like(self.terminated)
        for column in (valid, truncated):
            if column.shape != shape or column.dtype != torch.bool:
                raise ValueError("Expected boolean validity and truncation columns")
        _same_device(self.frames, self.actions, self.rewards, self.terminated, truncated, valid)
        if (~valid[:, :-1] & valid[:, 1:]).any():
            raise ValueError("Valid actions must form a prefix")
        if not valid[:, config.history - 1].all():
            raise ValueError("A segment cannot end before the first prediction target")
        end = self.terminated & valid
        timeout = truncated & valid
        if ((end | timeout)[:, :-1] & valid[:, 1:]).any():
            raise ValueError("A replay row cannot cross an episode boundary")
        rewards = self.rewards.float().masked_fill(~valid, 0)
        if not rewards.isfinite().all():
            raise ValueError("Non-finite reward in an observed transition")
        actions = self.actions.masked_fill(~valid, 0)
        _check_actions(actions, shape, config.num_actions)
        # One more frame than action is observable, even on terminal rows.
        observed = F.pad(valid, (1, 0), value=True)
        clean = self.frames.masked_fill(~observed[:, :, None, None, None], 0)
        return DiamondBatch(normalize_pixels(clean), actions, rewards, end, timeout, valid)

    def prefix(self, history: int) -> tuple[Tensor, Tensor]:
        """Return the observations and already executed actions for a reset."""
        if not 1 <= history <= self.frames.size(1):
            raise ValueError("History exceeds the observed prefix")
        return self.frames[:, :history], self.actions[:, :history - 1]


class Memory(NamedTuple):
    """Hidden and cell states of a single recurrent module."""

    hidden: Tensor
    cell: Tensor

    def select(self, indices: Tensor) -> "Memory":
        return Memory(self.hidden.index_select(0, indices), self.cell.index_select(0, indices))

    def update(self, active: Tensor, proposal: "Memory") -> "Memory":
        return Memory(
            _choose(active, proposal.hidden, self.hidden),
            _choose(active, proposal.cell, self.cell),
        )

    def detach(self) -> "Memory":
        return Memory(self.hidden.detach(), self.cell.detach())


@dataclass(frozen=True)
class DiamondState:
    """A branchable snapshot taken immediately before the next policy decision.

    Both recurrent memories have consumed transitions strictly before the
    current observation. The last image is the observation for this decision.
    Rollout operations build fresh states, leaving the source state reusable.
    """

    frames: Tensor
    actions: Tensor
    outcome: Memory
    policy: Memory
    alive: Tensor
    steps: Tensor

    @property
    def observation(self) -> Tensor:
        return self.frames[:, -1]

    @property
    def batch_size(self) -> int:
        return self.frames.size(0)

    def select(self, indices: Tensor) -> "DiamondState":
        """Fork or reorder rows. Repeated indices create independent storage."""
        if indices.ndim != 1 or not indices.numel() or indices.dtype != torch.long:
            raise ValueError("State selection needs a nonempty int64 vector")
        return DiamondState(
            self.frames.index_select(0, indices),
            self.actions.index_select(0, indices),
            self.outcome.select(indices),
            self.policy.select(indices),
            self.alive.index_select(0, indices),
            self.steps.index_select(0, indices),
        )

    def repeat(self, copies: int) -> "DiamondState":
        """Place all candidate trajectories for each initial row contiguously."""
        if type(copies) is not int or copies < 1:
            raise ValueError("Expected a positive number of branches")
        rows = torch.arange(self.batch_size, device=self.frames.device)
        return self.select(rows.repeat_interleave(copies))


@dataclass(frozen=True)
class SamplingConfig:
    """Settings for ODE integration independent of learned model parameters.

    Churn injects extra Gaussian noise at selected EDM levels. A zero value
    makes sampling deterministic for a given initial noise tensor.
    """

    steps: int = 3
    solver: Literal["euler", "heun"] = "euler"
    churn: float = 0.0
    churn_min: float = 0.0
    churn_max: float = 100.0
    quantize: bool = False

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("At least one integration step is required")
        if self.solver not in ("euler", "heun"):
            raise ValueError("Unknown integration rule")
        if not all(math.isfinite(x) for x in (self.churn, self.churn_min, self.churn_max)):
            raise ValueError("Churn parameters must be finite")
        if self.churn < 0 or not 0 <= self.churn_min <= self.churn_max:
            raise ValueError("Invalid EDM churn interval")


class FramePrediction(NamedTuple):
    """Per-example training error, reconstructed clean image and sampled level."""

    error: Tensor
    clean: Tensor
    level: Tensor


class SampleTrace(NamedTuple):
    """Optional state history for comparing numerical solvers."""

    frame: Tensor
    schedule: Tensor
    states: tuple[Tensor, ...]
    evaluations: int


class Outcome(NamedTuple):
    """Predictions of signed reward and true termination."""

    reward_logits: Tensor
    end_logits: Tensor
    memory: Memory

    def mean_reward(self) -> Tensor:
        probability = self.reward_logits.float().softmax(-1)
        return probability[..., 2] - probability[..., 0]

    def end_probability(self) -> Tensor:
        return self.end_logits.float().softmax(-1)[..., 1]


class Decision(NamedTuple):
    """Action distribution, baseline and recurrent state after reading a frame."""

    logits: Tensor
    value: Tensor
    memory: Memory


class WorldLoss(NamedTuple):
    """World losses averaged over the same valid prediction positions."""

    loss: Tensor
    image: Tensor
    reward: Tensor
    end: Tensor
    count: int


class Transition(NamedTuple):
    """Synthetic transition. The terminal observation remains available."""

    state: DiamondState
    action: Tensor
    reward: Tensor
    terminated: Tensor
    valid: Tensor
    end_probability: Tensor
    value: Tensor


class Imagination(NamedTuple):
    """Generated frames include the initial observation and one final successor."""

    frames: Tensor
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    valid: Tensor
    end_probabilities: Tensor
    final_state: DiamondState


class PolicyLoss(NamedTuple):
    """Policy gradient, baseline regression and exploration diagnostics."""

    loss: Tensor
    actor: Tensor
    critic: Tensor
    entropy: Tensor
    returns: Tensor
    advantages: Tensor
    count: int


# ---------------------------------------------------------------------------
# Conditioning and image backbones
# ---------------------------------------------------------------------------


def _group_norm(channels: int, groups: int) -> nn.GroupNorm:
    """Use at least two channels per group for 1x1 bottleneck feature maps."""
    divisor = math.gcd(channels, groups)
    if divisor == channels:
        divisor = math.gcd(channels, max(1, channels // 2))
    return nn.GroupNorm(divisor, channels, eps=1e-5)


def _run_block(block: nn.Module, features: Tensor, context: Tensor, enabled: bool) -> Tensor:
    """Optionally rematerialize activations during backpropagation."""
    if enabled and block.training and torch.is_grad_enabled():
        return checkpoint(block, features, context, use_reentrant=False)
    return block(features, context)


class ActionTimeConditioner(nn.Module):
    """Embed continuous noise levels and the ordered action window.

    The action at the final position causes the target transition. Flattening
    the action embeddings gives the projection a distinct set of parameters
    for each lag, preserving the order even when the same action repeats.
    """

    def __init__(self, config: DiamondConfig):
        super().__init__()
        width = config.condition_dim
        frequencies = torch.logspace(-1, 2, width // 2)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.time = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        action_dim = max(4, width // config.history)
        self.actions = nn.Embedding(config.num_actions, action_dim)
        self.combine = nn.Sequential(
            nn.Linear(action_dim * config.history, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, levels: Tensor, actions: Tensor) -> Tensor:
        phase = 2 * math.pi * levels[:, None].float() * self.frequencies.float()[None]
        fourier = torch.cat((phase.sin(), phase.cos()), dim=-1)
        temporal = self.time(fourier.to(self.actions.weight.dtype))
        ordered = self.actions(actions).flatten(1)
        return self.norm(temporal + self.combine(ordered))


class ConditionalResidualBlock(nn.Module):
    """A scale-and-shift residual block for the multiscale convolutional path."""

    def __init__(self, config: DiamondConfig, input_dim: int, output_dim: int):
        super().__init__()
        self.input_norm = _group_norm(input_dim, config.groups)
        self.output_norm = _group_norm(output_dim, config.groups)
        self.input_conv = nn.Conv2d(input_dim, output_dim, 3, padding=1)
        self.output_conv = nn.Conv2d(output_dim, output_dim, 3, padding=1)
        self.affine = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.condition_dim, 2 * output_dim),
        )
        self.shortcut = (
            nn.Identity() if input_dim == output_dim else nn.Conv2d(input_dim, output_dim, 1)
        )

    def forward(self, features: Tensor, context: Tensor) -> Tensor:
        hidden = self.input_conv(F.silu(self.input_norm(features)))
        scale, shift = self.affine(context).chunk(2, dim=-1)
        hidden = self.output_norm(hidden)
        hidden = hidden * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.shortcut(features) + self.output_conv(F.silu(hidden))


def _spatial_attention(query: Tensor, key: Tensor, value: Tensor, chunk: int) -> Tensor:
    """Split the query axis while keeping the full set of spatial keys.

    Each tile has its own queries and a complete denominator. The time axis
    of the environment is encoded in input channels and is never a key axis.
    """
    if query.size(2) <= chunk:
        return F.scaled_dot_product_attention(query, key, value)
    return torch.cat(
        [F.scaled_dot_product_attention(part, key, value) for part in query.split(chunk, dim=2)],
        dim=2,
    )


class BottleneckAttention(nn.Module):
    """Bidirectional spatial attention at the coarsest U-Net resolution."""

    def __init__(self, config: DiamondConfig):
        super().__init__()
        width = config.widths[-1]
        self.heads = config.heads
        self.chunk = config.attention_chunk
        self.norm = _group_norm(width, config.groups)
        self.qkv = nn.Conv2d(width, 3 * width, 1)
        self.project = nn.Conv2d(width, width, 1)

    def forward(self, features: Tensor) -> Tensor:
        batch, channels, height, width = features.shape
        projected = self.qkv(self.norm(features))
        vectors = projected.reshape(batch, 3, self.heads, channels // self.heads, height * width)
        query, key, value = vectors.transpose(-1, -2).unbind(1)
        attended = _spatial_attention(query, key, value, self.chunk)
        attended = attended.transpose(-1, -2).reshape_as(features)
        return features + self.project(attended)


class FeatureStage(nn.Module):
    """A resolution-preserving sequence of conditioned residual units."""

    def __init__(self, config: DiamondConfig, input_dim: int, output_dim: int):
        super().__init__()
        self.recompute = config.checkpoint_blocks
        self.layers = nn.ModuleList(
            ConditionalResidualBlock(config, input_dim if i == 0 else output_dim, output_dim)
            for i in range(config.blocks_per_level)
        )

    def forward(self, features: Tensor, context: Tensor) -> Tensor:
        for layer in self.layers:
            features = _run_block(layer, features, context, self.recompute)
        return features


class DiamondUNet(nn.Module):
    """Conditional U-Net with one skip connection at every resolution.

    The model accepts rectangular and odd-sized images. Each upsampling
    operation uses the recorded encoder geometry rather than assuming that
    strided convolutions preserved the exact ratio between adjacent levels.
    """

    def __init__(self, config: DiamondConfig):
        super().__init__()
        widths = config.widths
        self.input = nn.Conv2d((config.history + 1) * config.channels, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for i, width in enumerate(widths):
            self.encoder.append(FeatureStage(config, width, width))
            if i + 1 < len(widths):
                self.down.append(nn.Conv2d(width, widths[i + 1], 3, stride=2, padding=1))
        final = widths[-1]
        self.before = ConditionalResidualBlock(config, final, final)
        self.attention = BottleneckAttention(config)
        self.after = ConditionalResidualBlock(config, final, final)
        for i in reversed(range(len(widths))):
            width = widths[i]
            if i + 1 < len(widths):
                self.up.append(nn.Conv2d(widths[i + 1], width, 3, padding=1))
            self.decoder.append(FeatureStage(config, 2 * width, width))
        self.output = nn.Sequential(
            _group_norm(widths[0], config.groups),
            nn.SiLU(),
            nn.Conv2d(widths[0], config.channels, 3, padding=1),
        )

    def forward(self, pixels: Tensor, context: Tensor) -> Tensor:
        features = self.input(pixels)
        skips = []
        for i, encoder in enumerate(self.encoder):
            features = encoder(features, context)
            skips.append(features)
            if i < len(self.down):
                features = self.down[i](features)

        features = self.before(features, context)
        features = self.attention(features)
        features = self.after(features, context)
        for i, decoder in enumerate(self.decoder):
            skip = skips.pop()
            if i:
                features = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
                features = self.up[i - 1](features)
            features = decoder(torch.cat((features, skip), dim=1), context)
        return self.output(features)


class SpatialRotary(nn.Module):
    """Independent row and column rotations for a rectangular patch grid.

    The first half of each head tracks rows. The remaining channels track
    columns. Sharing phases across query and KV heads preserves relative
    positions when the groups contain different numbers of heads.
    """

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        if head_dim % 4:
            raise ValueError("Each spatial axis requires a complete set of rotary pairs")
        exponent = torch.arange(head_dim // 4).float() * (4.0 / head_dim)
        self.register_buffer("inverse", base ** -exponent, persistent=False)

    def phases(self, rows: int, columns: int) -> tuple[Tensor, Tensor]:
        row, column = torch.meshgrid(
            torch.arange(rows, device=self.inverse.device),
            torch.arange(columns, device=self.inverse.device),
            indexing="ij",
        )
        coords = torch.stack((row.flatten(), column.flatten()), dim=1)
        phase = (coords[..., None].float() * self.inverse.float()).flatten(1)
        return phase.cos(), phase.sin()

    @staticmethod
    def rotate(x: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        cosine, sine = phases
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack((a * cosine - b * sine, a * sine + b * cosine), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


class PatchAttention(nn.Module):
    """Grouped-query attention over noisy patches with per-head QK normalization."""

    def __init__(self, config: DiamondConfig):
        super().__init__()
        dim = config.transformer_dim
        self.width = dim // config.heads
        self.groups = config.heads // config.kv_heads
        self.chunk = config.attention_chunk
        self.projection_sizes = (dim, config.kv_heads * self.width, config.kv_heads * self.width)
        self.qkv = nn.Linear(dim, sum(self.projection_sizes), bias=False)
        self.q_norm = nn.LayerNorm(self.width)
        self.k_norm = nn.LayerNorm(self.width)
        self.project = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        query, key, value = (
            tensor.unflatten(-1, (-1, self.width)).transpose(1, 2)
            for tensor in self.qkv(hidden).split(self.projection_sizes, dim=-1)
        )
        query = SpatialRotary.rotate(self.q_norm(query), phases)
        key = SpatialRotary.rotate(self.k_norm(key), phases)
        if self.groups > 1:
            key = key.repeat_interleave(self.groups, dim=1)
            value = value.repeat_interleave(self.groups, dim=1)
        mixed = _spatial_attention(query, key, value, self.chunk)
        return self.project(mixed.transpose(1, 2).flatten(2))


class PatchTransformerBlock(nn.Module):
    """Time-conditioned residual attention and SwiGLU with adaptive normalization."""

    def __init__(self, config: DiamondConfig):
        super().__init__()
        dim = config.transformer_dim
        hidden = 8 * ((8 * dim // 3 + 7) // 8)
        self.attn_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.attention = PatchAttention(config)
        self.input = nn.Linear(dim, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 6 * dim))
        # A small initial gate keeps the path near identity while allowing
        # gradients to reach all sublayers on the first optimization step.
        nn.init.normal_(self.modulation[-1].weight, std=0.01)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: Tensor, context: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        params = self.modulation(context).unsqueeze(1)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = params.chunk(6, dim=-1)
        normalized = self.attn_norm(x) * (1 + scale_a) + shift_a
        x = x + gate_a * self.attention(normalized, phases)
        normalized = self.ffn_norm(x) * (1 + scale_m) + shift_m
        gate, value = self.input(normalized).chunk(2, dim=-1)
        return x + gate_m * self.output(F.silu(gate) * value)


class DiamondDiT(nn.Module):
    """Patch denoiser with spatial RoPE and joint action/time modulation.

    Frame history is stacked with the current noisy image before projection.
    Only the unknown frame is reconstructed. Right and bottom padding are
    removed after unpatchification so every sensor pixel contributes once.
    """

    def __init__(self, config: DiamondConfig):
        super().__init__()
        self.patch = config.patch_size
        self.recompute = config.checkpoint_blocks
        dim = config.transformer_dim
        inputs = (config.history + 1) * config.channels
        self.input = nn.Conv2d(inputs, dim, self.patch, stride=self.patch)
        self.rotary = SpatialRotary(dim // config.heads, config.rope_base)
        self.blocks = nn.ModuleList(
            PatchTransformerBlock(config) for _ in range(config.transformer_layers)
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.prediction = nn.Linear(dim, self.patch * self.patch * config.channels)

    def unpatchify(self, tokens: Tensor, rows: int, columns: int) -> Tensor:
        """Invert raster token ordering with channels stored last within each patch."""
        batch = tokens.size(0)
        tile = self.patch
        pixels = tokens.reshape(batch, rows, columns, tile, tile, -1)
        return pixels.permute(0, 5, 1, 3, 2, 4).reshape(batch, -1, rows * tile, columns * tile)

    def forward(self, pixels: Tensor, context: Tensor) -> Tensor:
        height, width = pixels.shape[-2:]
        padded = F.pad(pixels, (0, -width % self.patch, 0, -height % self.patch))
        grid = self.input(padded)
        rows, columns = grid.shape[-2:]
        phases = self.rotary.phases(rows, columns)
        hidden = grid.flatten(2).transpose(1, 2)
        for block in self.blocks:
            if self.recompute and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, hidden, context, phases, use_reentrant=False)
            else:
                hidden = block(hidden, context, phases)
        shift, scale = self.condition(context).unsqueeze(1).chunk(2, dim=-1)
        predictions = self.prediction(self.norm(hidden) * (1 + scale) + shift)
        return self.unpatchify(predictions, rows, columns)[..., :height, :width]


# ---------------------------------------------------------------------------
# Generative objectives and integration
# ---------------------------------------------------------------------------


class EDMScales(NamedTuple):
    """Broadcastable clean-signal coefficients and one scalar embedding per row."""

    input: Tensor
    skip: Tensor
    output: Tensor
    noise: Tensor


def edm_scales(levels: Tensor, sigma_data: float, offset_noise: float = 0.0) -> EDMScales:
    """Compute preconditioning for a clean image plus independent and offset noise.

    Channelwise offset noise is constant across spatial locations. It changes
    marginal variance by offset_noise squared. The same effective standard
    deviation must be used for both the training target and reconstruction.
    """
    if levels.ndim != 1 or not levels.numel() or not levels.isfinite().all() or (levels <= 0).any():
        raise ValueError("EDM levels must be finite positive scalars")
    if not 0 < sigma_data < math.inf or not 0 <= offset_noise < math.inf:
        raise ValueError("Invalid EDM signal or offset standard deviation")
    sigma = (levels.float().square() + offset_noise ** 2).sqrt()
    sigma = sigma[:, None, None, None]
    denominator = sigma.square() + sigma_data ** 2
    return EDMScales(
        denominator.rsqrt(),
        sigma_data ** 2 / denominator,
        sigma * sigma_data * denominator.rsqrt(),
        sigma.flatten().log() * 0.25,
    )


def integration_schedule(
    config: DiamondConfig,
    steps: int,
    *,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return exactly steps intervals, including both endpoints.

    EDM uses a decreasing power schedule with a final clean endpoint. Flow
    starts at unit Gaussian noise at time zero and ends at the data at one.
    A single EDM step goes directly from sigma_max to zero.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("The solver needs at least one step")
    if config.objective == "flow":
        return torch.linspace(0, 1, steps + 1, device=device)
    ramp = torch.linspace(0, 1, steps, dtype=torch.float64, device="cpu")
    high = config.sigma_max ** (1 / config.rho)
    low = config.sigma_min ** (1 / config.rho)
    positive = (high + ramp * (low - high)).pow(config.rho)
    return F.pad(positive.float(), (0, 1)).to(device)


class FrameGenerator(nn.Module):
    """Train and integrate one conditional distribution over the next image.

    The backbone outputs either an EDM residual in preconditioned coordinates
    or the velocity of a straight noise-to-data interpolant. The training
    path returns a clean estimate for optional autoregressive feedback.
    """

    def __init__(self, config: DiamondConfig):
        super().__init__()
        self.config = config
        self.conditioner = ActionTimeConditioner(config)
        self.backbone = DiamondUNet(config) if config.backbone == "unet" else DiamondDiT(config)

    def _input(self, frames: Tensor, actions: Tensor) -> Tensor:
        _check_frames(frames, self.config)
        if frames.size(1) != self.config.history:
            raise ValueError("Provide the configured number of context frames")
        _same_device(frames, actions, self.conditioner.actions.weight)
        _check_actions(actions, frames.shape[:2], self.config.num_actions)
        return normalize_pixels(frames)

    def _network(
        self,
        frames: Tensor,
        actions: Tensor,
        image: Tensor,
        time: Tensor,
    ) -> Tensor:
        """Run the selected backbone with only past observations and chosen actions."""
        context = self.conditioner(time, actions)
        history = frames.flatten(1, 2) / self.config.sigma_data
        joined = torch.cat((history, image), dim=1).to(context.dtype)
        return self.backbone(joined, context).float()

    def draw_levels(self, reference: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Draw lognormal EDM sigmas or logistic-normal flow times."""
        cfg = self.config
        z = _sample_normal((reference.size(0),), reference, generator)
        if cfg.objective == "flow":
            return (cfg.flow_time_mean + cfg.flow_time_std * z).sigmoid()
        log_sigma = cfg.log_sigma_mean + cfg.log_sigma_std * z
        return log_sigma.exp().clamp(cfg.sigma_min, cfg.sigma_max)

    def _edm(self, levels: Tensor) -> EDMScales:
        return edm_scales(levels, self.config.sigma_data, self.config.offset_noise)

    def forward(
        self,
        frames: Tensor,
        actions: Tensor,
        noisy: Tensor,
        levels: Tensor,
    ) -> Tensor:
        """Reconstruct a clean successor from an externally supplied noisy image.

        EDM levels are strictly positive. Flow times include the endpoints.
        The result is continuous and unclipped, which makes reconstruction
        errors observable to the caller.
        """
        frames = self._input(frames, actions)
        _same_device(frames, noisy, levels)
        if noisy.shape != frames[:, 0].shape or not noisy.is_floating_point():
            raise ValueError("A noisy successor must match the input image geometry")
        if levels.shape != frames.shape[:1] or not levels.isfinite().all() or not noisy.isfinite().all():
            raise ValueError("Expected one finite level per image and finite noise")
        if self.config.objective == "flow" and ((levels < 0) | (levels > 1)).any():
            raise ValueError("Flow time outside [0, 1]")
        return self._estimate(frames, actions, noisy.float(), levels.float())

    def _estimate(self, frames: Tensor, actions: Tensor, noisy: Tensor, levels: Tensor) -> Tensor:
        if self.config.objective == "flow":
            velocity = self._network(frames, actions, noisy, levels)
            return noisy + (1 - levels[:, None, None, None]) * velocity
        scales = self._edm(levels)
        output = self._network(frames, actions, noisy * scales.input, scales.noise)
        return scales.skip * noisy + scales.output * output

    def training_target(
        self,
        frames: Tensor,
        actions: Tensor,
        target: Tensor,
        *,
        levels: Tensor | None = None,
        noise: Tensor | None = None,
        offset: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> FramePrediction:
        """Evaluate the paired loss for one step with reproducible random inputs.

        noise is a standard normal tensor with the same geometry as target.
        offset is a standard normal draw of shape [B,C,1,1]. It is scaled by
        the configured standard deviation inside this method. Direct inputs
        allow deterministic solver and loss comparisons.
        """
        frames = self._input(frames, actions)
        target = normalize_pixels(target)
        _same_device(frames, target)
        if target.shape != frames[:, 0].shape:
            raise ValueError("Expected one clean successor image per row")
        if levels is None:
            levels = self.draw_levels(target, generator)
        if noise is None:
            noise = _sample_normal(target.shape, target, generator)
        _same_device(frames, levels, noise)
        if levels.shape != target.shape[:1] or not levels.isfinite().all():
            raise ValueError("Expected one finite level per example")
        if noise.shape != target.shape or not noise.isfinite().all():
            raise ValueError("Noise must match the target and be finite")
        levels = levels.float()
        noise = noise.float()
        scale = levels[:, None, None, None]
        if self.config.objective == "flow":
            if offset is not None or ((levels < 0) | (levels > 1)).any():
                raise ValueError("Flow accepts times in [0, 1] without EDM channel offsets")
            # Straight interpolation has a constant target velocity for a
            # fixed pair of noise and data endpoints.
            interpolated = torch.lerp(noise, target, scale)
            velocity = self._network(frames, actions, interpolated, levels)
            error = velocity - (target - noise)
            clean = interpolated + (1 - scale) * velocity
        else:
            scales = self._edm(levels)
            shape = (*target.shape[:2], 1, 1)
            if offset is None:
                if self.config.offset_noise:
                    offset = _sample_normal(shape, target, generator)
                else:
                    offset = target.new_zeros(shape)
            _same_device(target, offset)
            if offset.shape != shape or not offset.isfinite().all():
                raise ValueError("Expected one finite offset per example and color channel")
            perturbed = target + scale * noise + self.config.offset_noise * offset.float()
            predicted = self._network(frames, actions, scales.input * perturbed, scales.noise)
            desired = (target - scales.skip * perturbed) / scales.output
            error = predicted - desired
            clean = scales.skip * perturbed + scales.output * predicted
        return FramePrediction(error.square().flatten(1).mean(1), clean, levels)

    def _direction(self, frames: Tensor, actions: Tensor, x: Tensor, level: Tensor) -> Tensor:
        """Compute the vector field in the coordinates of the chosen solver."""
        levels = level.expand(x.size(0))
        if self.config.objective == "flow":
            return self._network(frames, actions, x, levels)
        estimate = self._estimate(frames, actions, x, levels)
        return (x - estimate.clamp(-1, 1)) / level

    @torch.no_grad()
    def sample(
        self,
        frames: Tensor,
        actions: Tensor,
        options: SamplingConfig = SamplingConfig(),
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
    ) -> SampleTrace:
        """Generate one image per row using Euler or explicit trapezoidal updates.

        The final EDM interval always uses Euler. A second evaluation at zero
        would divide by zero in the score-based vector field. Straight flow
        has a well-defined velocity at the endpoint, so Heun may use it.
        """
        frames = self._input(frames, actions)
        if options.churn and self.config.objective != "edm":
            raise ValueError("Churn is defined only for the EDM schedule")
        schedule = integration_schedule(self.config, options.steps, device=frames.device)
        if noise is None:
            noise = _sample_normal(frames[:, 0].shape, frames, generator)
        _same_device(frames, noise)
        if noise.shape != frames[:, 0].shape or not noise.isfinite().all():
            raise ValueError("Initial noise must match one image per row")
        x = noise.float()
        if self.config.objective == "edm":
            x = x * schedule[0]
        path = [x] if trace else []
        evaluations = 0
        amplitude = min(options.churn / options.steps, math.sqrt(2) - 1)

        for i in range(options.steps):
            start, finish = schedule[i], schedule[i + 1]
            if amplitude and options.churn_min <= start.item() <= options.churn_max:
                elevated = start * (1 + amplitude)
                deviation = (elevated.square() - start.square()).clamp_min(0).sqrt()
                x = x + deviation * _sample_normal(x.shape, x, generator)
                start = elevated
            velocity = self._direction(frames, actions, x, start)
            evaluations += 1
            delta = finish - start
            proposal = x + delta * velocity
            singular = self.config.objective == "edm" and i == options.steps - 1
            if options.solver == "heun" and not singular:
                corrected = self._direction(frames, actions, proposal, finish)
                evaluations += 1
                x = x + 0.5 * delta * (velocity + corrected)
            else:
                x = proposal
            if trace:
                path.append(x)
        if not x.isfinite().all():
            raise FloatingPointError("Image integration produced non-finite pixels")
        frame = x.clamp(-1, 1)
        if options.quantize:
            frame = normalize_pixels(quantize_pixels(frame))
        return SampleTrace(frame, schedule, tuple(path), evaluations)


# ---------------------------------------------------------------------------
# Recurrent predictors and bootstrapped returns
# ---------------------------------------------------------------------------


class ObservationEncoder(nn.Module):
    """Translate one image or a transition pair into a fixed-width embedding.

    A small spatial grid preserves relative object location before projection.
    Recurrent predictors own independent encoders so that a policy update can
    never alter the world model through shared feature parameters.
    """

    def __init__(self, config: DiamondConfig, channels: int):
        super().__init__()
        layers = []
        for width in config.widths:
            layers.extend((
                nn.Conv2d(channels, width, 3, stride=2, padding=1),
                _group_norm(width, config.groups),
                nn.SiLU(),
            ))
            channels = width
        self.features = nn.Sequential(*layers)
        self.output = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(channels * 4, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
        )

    def forward(self, image: Tensor) -> Tensor:
        dtype = self.features[0].weight.dtype
        return self.output(self.features(image.to(dtype)))


class RecurrentHead(nn.Module):
    """Common bookkeeping for separate one-step LSTM predictors."""

    def __init__(self, config: DiamondConfig):
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.recurrent = nn.LSTMCell(config.hidden_dim, config.hidden_dim)

    def initial(self, batch: int) -> Memory:
        prototype = self.recurrent.weight_hh
        return Memory(
            prototype.new_zeros(batch, self.hidden_dim),
            prototype.new_zeros(batch, self.hidden_dim),
        )

    def advance(self, x: Tensor, memory: Memory | None = None) -> Memory:
        if memory is None:
            memory = self.initial(x.size(0))
        return Memory(*self.recurrent(x, memory))


class OutcomePredictor(RecurrentHead):
    """Predict clipped reward and termination after observing the transition.

    The reward support is {-1, 0, +1}. A separate binary head describes
    true episode termination. Time limits belong to the data collector.
    """

    def __init__(self, config: DiamondConfig):
        super().__init__(config)
        self.encoder = ObservationEncoder(config, 2 * config.channels)
        self.embed = nn.Embedding(config.num_actions, config.hidden_dim)
        self.fuse = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
        )
        self.reward = nn.Linear(config.hidden_dim, 3)
        self.end = nn.Linear(config.hidden_dim, 2)

    def forward(
        self,
        observation: Tensor,
        action: Tensor,
        successor: Tensor,
        memory: Memory | None = None,
    ) -> Outcome:
        encoded = self.encoder(torch.cat((observation, successor), dim=1))
        conditioned = self.fuse(torch.cat((encoded, self.embed(action)), dim=-1))
        memory = self.advance(conditioned, memory)
        return Outcome(
            self.reward(memory.hidden).float(),
            self.end(memory.hidden).float(),
            memory,
        )


class RecurrentActorCritic(RecurrentHead):
    """A causal controller with a shared recurrent trunk and two output heads."""

    def __init__(self, config: DiamondConfig):
        super().__init__(config)
        self.encoder = ObservationEncoder(config, config.channels)
        self.actor = nn.Linear(config.hidden_dim, config.num_actions)
        self.critic = nn.Linear(config.hidden_dim, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observation: Tensor, memory: Memory | None = None) -> Decision:
        """Read the current frame before choosing the next discrete action."""
        features = self.encoder(observation)
        memory = self.advance(features, memory)
        logits = self.actor(memory.hidden)
        value = self.critic(memory.hidden).squeeze(-1)
        return Decision(logits.float(), value.float(), memory)

    def sequence(
        self,
        frames: Tensor,
        memory: Memory,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor, Memory]:
        """Compute logits and values on a padded trajectory in chronological order.

        Each valid action gets the value of its input frame and the value
        of its actual successor. The last observation provides the bootstrap
        for an unfinished trajectory. Invalid suffixes leave memory frozen.
        """
        if frames.ndim != 5 or valid.shape != (frames.size(0), frames.size(1) - 1):
            raise ValueError("Expected one more observation than action")
        if frames.size(1) < 2 or valid.dtype != torch.bool:
            raise ValueError("Expected at least one action and a boolean validity mask")
        # The first observation and all valid successors are consumed once.
        active = F.pad(valid, (1, 0), value=True)
        logits, values = [], []
        for i, image in enumerate(frames.unbind(1)):
            prediction = self(image, memory)
            memory = memory.update(active[:, i], prediction.memory)
            values.append(prediction.value)
            if i < valid.size(1):
                logits.append(prediction.logits)
        return torch.stack(logits, dim=1), torch.stack(values, dim=1), memory


@torch.no_grad()
def lambda_returns(
    rewards: Tensor,
    successor_values: Tensor,
    terminated: Tensor,
    *,
    truncated: Tensor | None = None,
    valid: Tensor | None = None,
    gamma: float = 0.99,
    trace_decay: float = 0.95,
) -> Tensor:
    """Compute finite-horizon lambda returns from transition-aligned successor values.

    Every matrix has shape [batch, time]. A true terminal discards the
    bootstrap. A truncation keeps V(x_next) but blocks later rewards.
    The same rule applies when the next column is padding or the horizon ends.
    For packed rows the caller must supply the pre-reset successor value at
    each time limit. Invalid cells may contain arbitrary sentinel values.
    """
    if rewards.ndim != 2 or not rewards.numel() or successor_values.shape != rewards.shape:
        raise ValueError("Expected aligned nonempty reward and successor value matrices")
    if truncated is None:
        truncated = torch.zeros_like(terminated)
    if valid is None:
        valid = torch.ones_like(terminated)
    for mask in (terminated, truncated, valid):
        if mask.shape != rewards.shape or mask.dtype != torch.bool:
            raise ValueError("Expected transition-aligned boolean masks")
    _same_device(rewards, successor_values, terminated, truncated, valid)
    if not 0 <= gamma <= 1 or not 0 <= trace_decay <= 1:
        raise ValueError("Discount and trace decay must lie in [0, 1]")
    dtype = torch.float64 if torch.float64 in (rewards.dtype, successor_values.dtype) else torch.float32
    observed = rewards.to(dtype).masked_fill(~valid, 0)
    values = successor_values.to(dtype).masked_fill(terminated | ~valid, 0)
    if not observed.isfinite().all() or not values.isfinite().all():
        raise ValueError("Non-finite reward or bootstrap on an active transition")
    result = torch.zeros_like(values)
    carry = torch.zeros_like(values[:, 0])
    for t in reversed(range(rewards.size(1))):
        at_boundary = terminated[:, t] | truncated[:, t]
        if t == rewards.size(1) - 1:
            continuation = values[:, t]
        else:
            use_trace = valid[:, t + 1] & ~at_boundary
            mixture = torch.lerp(values[:, t], carry, trace_decay)
            continuation = torch.where(use_trace, mixture, values[:, t])
        estimate = observed[:, t] + gamma * continuation
        carry = estimate.masked_fill(~valid[:, t], 0)
        result[:, t] = carry
    return result


def actor_critic_loss(
    logits: Tensor,
    values: Tensor,
    actions: Tensor,
    rewards: Tensor,
    terminated: Tensor,
    valid: Tensor,
    *,
    truncated: Tensor | None = None,
    gamma: float = 0.99,
    trace_decay: float = 0.95,
    value_weight: float = 0.5,
    entropy_weight: float = 0.01,
    normalize_advantage: bool = False,
) -> PolicyLoss:
    """Optimize a categorical actor and value head using stopped-gradient targets.

    The input values include a final bootstrap column. No gradient passes
    through the target, the sampled action or the world model. Entropy and
    value regression use exactly the same set of active actions as the actor.
    """
    if logits.ndim != 3 or actions.shape != logits.shape[:2] or rewards.shape != actions.shape:
        raise ValueError("Expected logits [B,T,A] and actions and rewards [B,T]")
    if values.shape != (actions.size(0), actions.size(1) + 1):
        raise ValueError("Value estimates need one extra bootstrap column")
    if valid.shape != actions.shape or valid.dtype != torch.bool or not valid.any():
        raise ValueError("At least one valid action is required")
    if not 0 <= value_weight < math.inf or not 0 <= entropy_weight < math.inf:
        raise ValueError("Loss weights must be finite and nonnegative")
    _same_device(logits, actions, valid, rewards, values)
    active_actions = actions[valid]
    _check_actions(active_actions, active_actions.shape, logits.size(-1))
    targets = lambda_returns(
        rewards,
        values[:, 1:],
        terminated,
        truncated=truncated,
        valid=valid,
        gamma=gamma,
        trace_decay=trace_decay,
    )
    baseline = values[:, :-1].float()
    advantage = (targets - baseline.detach()).masked_fill(~valid, 0)
    if normalize_advantage and active_actions.numel() > 1:
        sample = advantage[valid]
        centered = (sample - sample.mean()) / sample.std(unbiased=False).clamp_min(1e-6)
        advantage = advantage.masked_scatter(valid, centered)
    # Select before log_softmax so NaNs in padding cannot poison gradients.
    log_probs = logits[valid].float().log_softmax(dim=-1)
    chosen = log_probs.gather(1, active_actions[:, None]).squeeze(1)
    actor = -(chosen * advantage[valid]).mean()
    critic = (baseline[valid] - targets[valid]).square().mean()
    entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
    total = actor + value_weight * critic - entropy_weight * entropy
    if not total.isfinite():
        raise FloatingPointError("Non-finite actor-critic objective")
    return PolicyLoss(total, actor, critic, entropy, targets, advantage, active_actions.numel())


# ---------------------------------------------------------------------------
# Integrated model: supervised dynamics, recurrent state and imagined policy
# ---------------------------------------------------------------------------


class DiamondModel(PreTrainedModel):
    """A trainable pixel world model with a recurrent discrete action policy.

    Use forward for a single denoising estimate, world_loss for supervised
    transition fitting and imagine for batched policy rollouts. Sampled images
    are detached before actor-critic updates. Inference snapshots are valid
    only for the model parameters and device that produced them.
    """

    config_class = DiamondConfig

    def __init__(self, config: DiamondConfig):
        super().__init__(config)
        self.generator = FrameGenerator(config)
        self.outcome = OutcomePredictor(config)
        self.policy = RecurrentActorCritic(config)

    @property
    def device(self) -> torch.device:
        return self.generator.conditioner.actions.weight.device

    def world_parameters(self):
        """Yield exactly the denoiser and transition predictor parameters."""
        yield from self.generator.parameters()
        yield from self.outcome.parameters()

    def forward(
        self,
        frames: Tensor,
        actions: Tensor,
        noisy: Tensor,
        levels: Tensor,
    ) -> Tensor:
        """Estimate the next clean image from K frames and K actions."""
        return self.generator(frames, actions, noisy, levels)

    def _batch(self, batch: DiamondBatch) -> DiamondBatch:
        if batch.frames.device != self.device:
            raise ValueError("Move the replay batch to the model device before training")
        return batch.prepare(self.config)

    def world_loss(
        self,
        batch: DiamondBatch,
        *,
        feedback: float = 0.0,
        reward_weight: float = 1.0,
        end_weight: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> WorldLoss:
        """Fit conditional images, signed rewards and true terminal events.

        Start scoring at the first complete context. Earlier transitions
        warm up the outcome LSTM. The feedback probability replaces a true
        frame with a detached clean estimate in the next denoising context.
        Outcome supervision always uses the actual observed transition.

        Each valid supervised target contributes once, including the last
        observation of a terminal episode. Shorter rows never change the
        denominator of longer rows through padding.
        """
        if not 0 <= feedback <= 1:
            raise ValueError("Feedback probability must lie in [0, 1]")
        if not 0 <= reward_weight < math.inf or not 0 <= end_weight < math.inf:
            raise ValueError("Expected finite nonnegative outcome weights")
        data = self._batch(batch)
        history = self.config.history
        context = data.frames[:, :history]
        memory = self.outcome.initial(data.frames.size(0))
        image_terms, reward_terms, end_terms = [], [], []
        for t in range(data.actions.size(1)):
            valid = data.valid[:, t]
            if not valid.any():
                break
            current = data.frames[:, t]
            successor = data.frames[:, t + 1]
            result = self.outcome(current, data.actions[:, t], successor, memory)
            memory = memory.update(valid, result.memory)
            if t < history - 1:
                continue

            window = data.actions[:, t + 1 - history:t + 1]
            image = self.generator.training_target(
                context[valid],
                window[valid],
                successor[valid],
                generator=generator,
            )
            image_terms.append(image.error)
            reward_class = data.rewards[valid, t].sign().long() + 1
            end_class = data.terminated[valid, t].long()
            reward_terms.append(F.cross_entropy(result.reward_logits[valid], reward_class, reduction="none"))
            end_terms.append(F.cross_entropy(result.end_logits[valid], end_class, reduction="none"))

            # Never write predictions into the source replay tensor. Gradients
            # through the optional feedback would couple unrelated noise draws.
            if feedback and t + 1 < data.actions.size(1):
                predicted = image.clean.detach().clamp(-1, 1)
                replacement = successor.clone()
                use_model = torch.rand(predicted.size(0), device=self.device, generator=generator) < feedback
                replacement[valid] = _choose(use_model, predicted, successor[valid])
                successor = replacement
            context = torch.cat((context[:, 1:], successor[:, None]), dim=1)

        errors = torch.cat(image_terms)
        image_loss = errors.mean()
        reward_loss = torch.cat(reward_terms).mean()
        end_loss = torch.cat(end_terms).mean()
        total = image_loss + reward_weight * reward_loss + end_weight * end_loss
        if not total.isfinite():
            raise FloatingPointError("Non-finite world objective")
        return WorldLoss(total, image_loss, reward_loss, end_loss, errors.numel())

    @torch.no_grad()
    def reset(self, frames: Tensor, actions: Tensor) -> DiamondState:
        """Warm both recurrent modules from one uninterrupted observed prefix.

        For N observations supply N-1 historical actions. Prefixes can be
        longer than the generator context. Recurrent modules see every past
        transition, while only the last K observations enter the denoiser.
        The final observation has not yet been presented to the controller.
        """
        _check_frames(frames, self.config)
        n, length = frames.shape[:2]
        if length < self.config.history:
            raise ValueError("Insufficient observations to initialize a world state")
        _check_actions(actions, (n, length - 1), self.config.num_actions)
        _same_device(frames, actions, self.outcome.embed.weight)
        frames = normalize_pixels(frames)
        outcome = self.outcome.initial(n)
        policy = self.policy.initial(n)
        for i in range(length - 1):
            previous = frames[:, i]
            policy = self.policy(previous, policy).memory
            outcome = self.outcome(previous, actions[:, i], frames[:, i + 1], outcome).memory
        start = length - self.config.history
        return DiamondState(
            frames[:, start:].clone(),
            actions[:, start:].clone(),
            outcome,
            policy,
            torch.ones(n, dtype=torch.bool, device=self.device),
            torch.zeros(n, dtype=torch.long, device=self.device),
        )

    def _check_state(self, state: DiamondState) -> None:
        """Reject incompatible snapshots before appending any generated data."""
        _check_frames(state.frames, self.config)
        n = state.batch_size
        if state.frames.device != self.device or state.frames.size(1) != self.config.history:
            raise ValueError("State context or device differs from the current model")
        _check_actions(state.actions, (n, self.config.history - 1), self.config.num_actions)
        if state.alive.dtype != torch.bool or state.alive.shape != (n,):
            raise ValueError("Malformed live mask")
        if state.steps.shape != (n,) or state.steps.dtype != torch.long:
            raise ValueError("Malformed step counters")
        _same_device(state.frames, state.actions, state.steps, state.alive, *state.policy, *state.outcome)
        for tensor in (*state.outcome, *state.policy):
            if tensor.shape != (n, self.config.hidden_dim):
                raise ValueError("Recurrent memory dimensions differ from the current model")

    @torch.no_grad()
    def reset_rows(self, state: DiamondState, rows: Tensor, frames: Tensor, actions: Tensor) -> DiamondState:
        """Replace selected trajectories after asynchronous episode boundaries.

        A fresh burn-in is required for each replacement. Unselected rows
        retain their complete observation, memory and step counters.
        """
        self._check_state(state)
        if rows.ndim != 1 or rows.dtype != torch.long or rows.numel() != frames.size(0):
            raise ValueError("Provide one row index per new episode")
        _same_device(state.frames, rows)
        if rows.unique().numel() != rows.numel() or ((rows < 0) | (rows >= state.batch_size)).any():
            raise ValueError("Reset indices must be unique and in range")
        fresh = self.reset(frames, actions)
        if fresh.frames.shape[1:] != state.frames.shape[1:]:
            raise ValueError("Reset observations must match the existing image geometry")

        def insert(original: Tensor, replacement: Tensor) -> Tensor:
            return original.index_copy(0, rows, replacement)

        def replace_memory(original: Memory, replacement: Memory) -> Memory:
            return Memory(insert(original.hidden, replacement.hidden), insert(original.cell, replacement.cell))

        return DiamondState(
            insert(state.frames, fresh.frames),
            insert(state.actions, fresh.actions),
            replace_memory(state.outcome, fresh.outcome),
            replace_memory(state.policy, fresh.policy),
            insert(state.alive, fresh.alive),
            insert(state.steps, fresh.steps),
        )

    @torch.no_grad()
    def _append(
        self,
        state: DiamondState,
        decision: Decision,
        action: Tensor,
        frame: Tensor,
        result: Outcome,
        terminated: Tensor,
    ) -> DiamondState:
        """Append a transition once and keep all previously finished rows frozen."""
        active = state.alive
        frames = torch.cat((state.frames[:, 1:], frame[:, None]), dim=1)
        actions = torch.cat((state.actions, action[:, None]), dim=1)[:, 1:]
        return DiamondState(
            _choose(active, frames, state.frames),
            _choose(active, actions, state.actions),
            state.outcome.update(active, result.memory),
            state.policy.update(active, decision.memory),
            active & ~terminated,
            state.steps + active.long(),
        )

    @torch.no_grad()
    def observe(
        self,
        state: DiamondState,
        action: Tensor,
        successor: Tensor,
        done: Tensor,
    ) -> DiamondState:
        """Advance with real evidence, for online collection or replanning.

        done includes time-limit resets because both forms of boundary retire
        a live environment. Training uses separate terminated and truncated
        columns to preserve their distinct bootstrap semantics.
        """
        self._check_state(state)
        _check_actions(action, (state.batch_size,), self.config.num_actions)
        _same_device(state.frames, action, successor, done)
        if successor.shape != state.observation.shape or done.shape != state.alive.shape or done.dtype != torch.bool:
            raise ValueError("Expected one observation and boundary flag per environment")
        successor = normalize_pixels(successor)
        decision = self.policy(state.observation, state.policy)
        result = self.outcome(state.observation, action, successor, state.outcome)
        return self._append(state, decision, action, successor, result, done)

    @torch.no_grad()
    def step(
        self,
        state: DiamondState,
        action: Tensor | None = None,
        *,
        options: SamplingConfig = SamplingConfig(),
        outcomes: Literal["sample", "mode", "expectation"] = "sample",
        temperature: float = 1.0,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Transition:
        """Execute a supplied or policy-selected action in the learned environment.

        Mode uses argmax outcomes. Expectation returns a mean reward and a
        termination probability without drawing a discrete terminal event.
        That mode is intended for survival-weighted open-loop planning.
        Temperature zero selects greedy actions independently of the outcome
        rule. Finished rows are inert until explicitly reset.
        """
        self._check_state(state)
        if outcomes not in ("sample", "mode", "expectation") or not 0 <= temperature < math.inf:
            raise ValueError("Invalid outcome mode or policy temperature")
        if action is not None:
            _check_actions(action, (state.batch_size,), self.config.num_actions)
            _same_device(action, state.frames)
        active = state.alive
        if not active.any():
            zeros = state.frames.new_zeros(state.batch_size)
            return Transition(state, state.steps.new_zeros(state.batch_size), zeros, active, active, zeros, zeros)

        decision = self.policy(state.observation, state.policy)
        if action is None:
            if temperature:
                action = _sample_classes(decision.logits / temperature, generator)
            else:
                action = decision.logits.argmax(dim=-1)
        action = action.masked_fill(~active, 0)
        history = torch.cat((state.actions, action[:, None]), dim=1)
        frame = self.generator.sample(
            state.frames,
            history,
            options,
            generator=generator,
            noise=noise,
        ).frame
        result = self.outcome(state.observation, action, frame, state.outcome)
        if outcomes == "expectation":
            reward = result.mean_reward()
            terminal = torch.zeros_like(active)
        elif outcomes == "mode":
            reward = result.reward_logits.argmax(-1).float() - 1
            terminal = result.end_logits.argmax(-1).bool()
        else:
            reward = _sample_classes(result.reward_logits, generator).float() - 1
            terminal = _sample_classes(result.end_logits, generator).bool()

        terminal = terminal & active
        updated = self._append(state, decision, action, frame, result, terminal)
        return Transition(
            updated,
            action,
            reward.masked_fill(~active, 0),
            terminal,
            active,
            result.end_probability().masked_fill(~active, 0),
            decision.value.masked_fill(~active, 0),
        )

    @torch.no_grad()
    def imagine(
        self,
        state: DiamondState,
        horizon: int,
        *,
        actions: Tensor | None = None,
        options: SamplingConfig = SamplingConfig(),
        outcomes: Literal["sample", "mode", "expectation"] = "sample",
        temperature: float = 1.0,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Imagination:
        """Generate exactly horizon transitions, including masked terminal suffixes.

        Optional action and noise tapes allow controlled counterfactuals.
        A noise tape fixes the initial Gaussian draws. Disable churn and
        provide explicit actions and deterministic outcomes for exact replay.
        """
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Imagination requires a positive integer horizon")
        if actions is not None:
            _check_actions(actions, (state.batch_size, horizon), self.config.num_actions)
        if noise is not None and noise.shape != (state.batch_size, horizon, *state.frames.shape[2:]):
            raise ValueError("Expected one initial noise image per step")
        frames = [state.observation]
        taken, rewards, ends, valid, probabilities = [], [], [], [], []
        for t in range(horizon):
            transition = self.step(
                state,
                None if actions is None else actions[:, t],
                options=options,
                outcomes=outcomes,
                temperature=temperature,
                noise=None if noise is None else noise[:, t],
                generator=generator,
            )
            state = transition.state
            frames.append(state.observation)
            taken.append(transition.action)
            rewards.append(transition.reward)
            ends.append(transition.terminated)
            valid.append(transition.valid)
            probabilities.append(transition.end_probability)
        return Imagination(
            torch.stack(frames, dim=1),
            torch.stack(taken, dim=1),
            torch.stack(rewards, dim=1),
            torch.stack(ends, dim=1),
            torch.stack(valid, dim=1),
            torch.stack(probabilities, dim=1),
            state,
        )

    def policy_loss(
        self,
        state: DiamondState,
        horizon: int,
        *,
        options: SamplingConfig = SamplingConfig(),
        gamma: float = 0.99,
        trace_decay: float = 0.95,
        value_weight: float = 0.5,
        entropy_weight: float = 0.01,
        normalize_advantage: bool = False,
        generator: torch.Generator | None = None,
    ) -> PolicyLoss:
        """Sample on-policy in the world and rescore with recurrent backpropagation.

        Start from the same detached policy memory on both passes. Sampling
        is gradient-free. The second pass reconstructs the logits in sequence
        order, retaining temporal gradients only within this imagination.
        """
        if not state.alive.any():
            raise ValueError("Reset at least one environment before policy training")
        rollout = self.imagine(state, horizon, options=options, generator=generator)
        logits, values, _ = self.policy.sequence(rollout.frames, state.policy.detach(), rollout.valid)
        return actor_critic_loss(
            logits,
            values,
            rollout.actions,
            rollout.rewards,
            rollout.terminated,
            rollout.valid,
            gamma=gamma,
            trace_decay=trace_decay,
            value_weight=value_weight,
            entropy_weight=entropy_weight,
            normalize_advantage=normalize_advantage,
        )


# ---------------------------------------------------------------------------
# Multi-step diagnostics and action planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastMetrics:
    """Sufficient statistics per forecast distance, suitable for batch merging.

    Pixel errors use the model range [-1, 1]. The reward metric compares
    expected signed reward with the sign of the actual feedback. The Brier
    score measures the calibration of the terminal probability.
    """

    count: Tensor
    squared_error: Tensor
    absolute_error: Tensor
    reward_error: Tensor
    end_brier: Tensor
    end_correct: Tensor

    def merge(self, other: "ForecastMetrics") -> "ForecastMetrics":
        """Combine independent partitions without averaging unweighted means."""
        if self.count.shape != other.count.shape:
            raise ValueError("Forecast horizons differ")
        return ForecastMetrics(
            self.count + other.count,
            self.squared_error + other.squared_error,
            self.absolute_error + other.absolute_error,
            self.reward_error + other.reward_error,
            self.end_brier + other.end_brier,
            self.end_correct + other.end_correct,
        )

    def rows(self) -> list[dict]:
        """Convert to JSON-compatible rows, leaving unobserved horizons empty."""
        output = []
        for i, count in enumerate(self.count.tolist()):
            row = {"horizon": i + 1, "count": count}
            if count:
                mse = self.squared_error[i].item() / count
                row.update(
                    pixel_mse=mse,
                    pixel_mae=self.absolute_error[i].item() / count,
                    reward_mae=self.reward_error[i].item() / count,
                    end_brier=self.end_brier[i].item() / count,
                    end_accuracy=self.end_correct[i].item() / count,
                )
            output.append(row)
        return output


@torch.no_grad()
def evaluate_forecast(
    model: DiamondModel,
    batch: DiamondBatch,
    *,
    options: SamplingConfig = SamplingConfig(),
    teacher_forcing: bool = False,
    noise: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> ForecastMetrics:
    """Compare generated successors to a real episode under its recorded actions.

    Use a shared initial noise tape to isolate accumulated error. With teacher
    forcing, the next transition starts from real observations and real LSTM
    history. Without it, all subsequent observations are synthetic. In both
    cases the outcome predictor scores the generated successor and the real
    boundaries decide which examples to count.
    """
    data = model._batch(batch)
    history = model.config.history
    state = model.reset(*data.prefix(history))
    horizon = data.actions.size(1) - history + 1
    if noise is not None:
        if noise.shape != (state.batch_size, horizon, *state.frames.shape[2:]):
            raise ValueError("Forecast noise must align with the prediction window")
        _same_device(noise, state.frames)
    count = torch.zeros(horizon, dtype=torch.long, device=model.device)
    sums = torch.zeros(5, horizon, dtype=torch.float64, device=model.device)
    for i in range(horizon):
        t = history - 1 + i
        valid = data.valid[:, t]
        if not valid.any():
            break
        action = data.actions[:, t]
        action_window = torch.cat((state.actions, action[:, None]), dim=1)
        prediction = model.generator.sample(
            state.frames,
            action_window,
            options,
            noise=None if noise is None else noise[:, i],
            generator=generator,
        ).frame
        outcome = model.outcome(state.observation, action, prediction, state.outcome)
        actual = data.frames[:, t + 1]
        pixel_error = (prediction - actual).flatten(1)
        reward_error = outcome.mean_reward() - data.rewards[:, t].sign()
        end = outcome.end_probability()
        truth = data.terminated[:, t]
        scores = torch.stack((
            pixel_error.square().mean(1),
            pixel_error.abs().mean(1),
            reward_error.abs(),
            (end - truth.float()).square(),
            ((end > 0.5) == truth).float(),
        ))
        sums[:, i] = scores[:, valid].double().sum(1)
        count[i] = valid.sum()
        boundary = truth | data.truncated[:, t] | ~valid
        if teacher_forcing:
            state = model.observe(state, action, actual, boundary)
        else:
            decision = model.policy(state.observation, state.policy)
            state = model._append(state, decision, action, prediction, outcome, boundary)
    return ForecastMetrics(count, *sums.unbind(0))


@dataclass(frozen=True)
class PlannerConfig:
    """Settings for categorical cross-entropy method planning.

    population and elites count action sequences per environment. Particles
    are independent image noise trajectories per candidate. The same noise
    is reused across candidates and iterations so rankings compare actions
    under identical disturbances. candidate_chunk bounds the number of
    simultaneous sequence branches per environment.
    """

    horizon: int = 5
    population: int = 32
    elites: int = 6
    iterations: int = 3
    particles: int = 2
    candidate_chunk: int = 8
    discount: float = 0.99
    smoothing: float = 0.2
    exploration: float = 0.05
    risk_penalty: float = 0.0
    bootstrap: bool = True

    def __post_init__(self):
        counts = (
            self.horizon,
            self.population,
            self.elites,
            self.iterations,
            self.particles,
            self.candidate_chunk,
        )
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("All planning dimensions must be positive integers")
        if self.elites > self.population:
            raise ValueError("Elites must be drawn from the candidate population")
        if not 0 <= self.discount <= 1 or not 0 <= self.smoothing < 1:
            raise ValueError("Invalid discount or smoothing strength")
        if not 0 <= self.exploration <= 1 or not 0 <= self.risk_penalty < math.inf:
            raise ValueError("Expected nonnegative finite risk and a valid exploration fraction")


class CandidateScores(NamedTuple):
    """Monte Carlo return statistics for each proposed action sequence."""

    expected: Tensor
    deviation: Tensor
    objective: Tensor


class DiamondPlan(NamedTuple):
    """Best evaluated sequence and final categorical proposal distribution."""

    actions: Tensor
    score: Tensor
    probabilities: Tensor
    best_by_iteration: Tensor

    @property
    def first_action(self) -> Tensor:
        """Execute only this action when using receding-horizon control."""
        return self.actions[:, 0]

    def shifted_prior(self) -> Tensor:
        """Drop the executed action and use a uniform distribution at the new tail."""
        tail = torch.full_like(self.probabilities[:, :1], 1 / self.probabilities.size(-1))
        return torch.cat((self.probabilities[:, 1:], tail), dim=1)


def survival_return(
    rewards: Tensor,
    end_probabilities: Tensor,
    bootstrap: Tensor,
    discount: float,
) -> Tensor:
    """Integrate stopping probabilities while preserving the terminal reward.

    At each step the reward is collected before termination is tested.
    A terminal transition therefore removes only future terms. The value
    bootstrap receives every survival factor in the action sequence.
    """
    if rewards.ndim < 1 or not rewards.numel() or rewards.shape != end_probabilities.shape:
        raise ValueError("Rewards and termination probabilities must have the same nonempty shape")
    if bootstrap.shape != rewards.shape[:-1]:
        raise ValueError("Expected one bootstrap value per trajectory")
    if not 0 <= discount <= 1:
        raise ValueError("Discount must lie in [0, 1]")
    if not all(column.isfinite().all() for column in (rewards, end_probabilities, bootstrap)):
        raise ValueError("Planning inputs must be finite")
    if ((end_probabilities < 0) | (end_probabilities > 1)).any():
        raise ValueError("Expected probabilities in [0, 1]")
    value = bootstrap
    for t in reversed(range(rewards.size(-1))):
        value = rewards[..., t] + discount * (1 - end_probabilities[..., t]) * value
    return value


class DiamondPlanner:
    """Model-predictive control using sampled discrete action sequences.

    The planner evaluates a population without modifying the agent, replay
    data or starting state. The probability of surviving an action scales
    subsequent rewards. An optional penalty subtracts the empirical standard
    deviation across particles from the candidate's expected return.
    """

    def __init__(
        self,
        model: DiamondModel,
        config: PlannerConfig = PlannerConfig(),
        options: SamplingConfig = SamplingConfig(),
    ):
        if options.churn:
            raise ValueError("Planning with shared noise requires zero churn")
        self.model = model
        self.config = config
        self.options = options

    def _noise(self, state: DiamondState, generator: torch.Generator | None) -> Tensor:
        cfg = self.config
        shape = (state.batch_size, cfg.particles, cfg.horizon, *state.observation.shape[1:])
        return _sample_normal(shape, state.frames, generator)

    @torch.no_grad()
    def evaluate(
        self,
        state: DiamondState,
        candidates: Tensor,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CandidateScores:
        """Score actions of shape [batch, candidates, horizon] in bounded chunks."""
        self.model._check_state(state)
        if not state.alive.all():
            raise ValueError("Reset finished rows before planning")
        cfg = self.config
        batch = state.batch_size
        if candidates.ndim != 3 or not candidates.size(1):
            raise ValueError("Supply at least one complete candidate per row")
        _check_actions(
            candidates,
            (batch, candidates.size(1), cfg.horizon),
            self.model.config.num_actions,
        )
        if noise is None:
            noise = self._noise(state, generator)
        expected = (batch, cfg.particles, cfg.horizon, *state.observation.shape[1:])
        if noise.shape != expected or not noise.isfinite().all():
            raise ValueError("Expected a finite shared noise tape per particle")
        _same_device(state.frames, candidates, noise)

        statistics = []
        for group in candidates.split(cfg.candidate_chunk, dim=1):
            size = group.size(1)
            # The flat batch is ordered by environment, candidate, particle.
            # Every candidate for a given environment receives the same tape.
            branches = state.repeat(size * cfg.particles)
            tape = noise[:, None].expand(-1, size, *noise.shape[1:]).flatten(0, 2)
            actions = group[:, :, None].expand(-1, -1, cfg.particles, -1).flatten(0, 2)
            rollout = self.model.imagine(
                branches,
                cfg.horizon,
                actions=actions,
                options=self.options,
                outcomes="expectation",
                noise=tape,
            )
            if cfg.bootstrap:
                last = rollout.final_state
                bootstrap = self.model.policy(last.observation, last.policy).value
            else:
                bootstrap = torch.zeros_like(rollout.rewards[:, 0])
            returns = survival_return(
                rollout.rewards,
                rollout.end_probabilities,
                bootstrap,
                cfg.discount,
            )
            statistics.append(returns.reshape(batch, size, cfg.particles))

        values = torch.cat(statistics, dim=1)
        deviation, expected_return = torch.std_mean(values, dim=-1, unbiased=False)
        objective = expected_return - cfg.risk_penalty * deviation
        return CandidateScores(expected_return, deviation, objective)

    def _prior(self, state: DiamondState, prior: Tensor | None) -> Tensor:
        shape = (state.batch_size, self.config.horizon, self.model.config.num_actions)
        if prior is None:
            return state.frames.new_full(shape, 1 / shape[-1])
        _same_device(state.frames, prior)
        if prior.shape != shape or not prior.is_floating_point() or not prior.isfinite().all():
            raise ValueError("Expected finite [batch, horizon, actions] proposal probabilities")
        normalizer = prior.float().sum(-1, keepdim=True)
        if (prior < 0).any() or (normalizer <= 0).any() or not normalizer.isfinite().all():
            raise ValueError("Each proposal row needs positive finite mass")
        return prior.float() / normalizer

    @torch.no_grad()
    def plan(
        self,
        state: DiamondState,
        *,
        prior: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> DiamondPlan:
        """Update discrete proposal probabilities from elite action counts.

        Retain the best sequence across iterations. Returning an evaluated
        sequence avoids accidentally executing a low-value combination of
        individually common actions from incompatible plans.
        """
        cfg = self.config
        probabilities = self._prior(state, prior)
        noise = self._noise(state, generator)
        best_actions = probabilities.argmax(dim=-1)
        best_score = state.frames.new_full((state.batch_size,), -torch.inf)
        history = []
        rows = torch.arange(state.batch_size, device=state.frames.device)

        for iteration in range(cfg.iterations):
            sampled = torch.multinomial(
                probabilities.flatten(0, 1),
                cfg.population,
                replacement=True,
                generator=generator,
            )
            candidates = sampled.reshape(state.batch_size, cfg.horizon, cfg.population).transpose(1, 2)
            if iteration:
                candidates[:, 0] = best_actions
            scores = self.evaluate(state, candidates, noise=noise)
            ranking = torch.argsort(scores.objective, dim=1, descending=True, stable=True)
            elite_indices = ranking[:, :cfg.elites]
            elite = candidates[rows[:, None], elite_indices]
            score = scores.objective[rows, ranking[:, 0]]
            improve = score > best_score
            best_actions = _choose(improve, elite[:, 0], best_actions)
            best_score = torch.maximum(best_score, score)
            history.append(best_score)
            counts = F.one_hot(elite, probabilities.size(-1)).float().mean(dim=1)
            smoothed = torch.lerp(counts, probabilities, cfg.smoothing)
            uniform = 1 / probabilities.size(-1)
            probabilities = smoothed * (1 - cfg.exploration) + cfg.exploration * uniform

        return DiamondPlan(best_actions, best_score, probabilities, torch.stack(history, dim=1))

    @torch.no_grad()
    def compare_first_actions(
        self,
        state: DiamondState,
        continuation: Tensor,
        *,
        legal: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CandidateScores:
        """Evaluate every first action under a fixed continuation and common noise.

        This diagnostic isolates the consequence of the first decision from
        later policy choices. A legality mask can exclude impossible actions
        from argmax. Raw statistics remain visible for every action. For a
        one-step horizon pass an empty int64 tensor of shape [batch, 0].

        The output matrices have one column per action in vocabulary order.
        The objective of each excluded action is negative infinity. Illegal
        actions are evaluated only inside the learned model and never sent
        to an external environment.
        """
        batch = state.batch_size
        count = self.model.config.num_actions
        _same_device(state.frames, continuation)
        _check_actions(
            continuation,
            (batch, self.config.horizon - 1),
            count,
        )
        if legal is not None:
            _same_device(state.frames, legal)
            if legal.shape != (batch, count) or legal.dtype != torch.bool:
                raise ValueError("Expected a boolean legality mask per starting observation")
            if not legal.any(dim=1).all():
                raise ValueError("Each environment requires at least one legal action")
        first = torch.arange(count, device=state.frames.device)
        first = first.view(1, count, 1).expand(batch, -1, -1)
        later = continuation[:, None, :].expand(-1, count, -1)
        candidates = torch.cat((first, later), dim=2)
        scores = self.evaluate(state, candidates, generator=generator)
        if legal is None:
            return scores
        return CandidateScores(
            scores.expected,
            scores.deviation,
            scores.objective.masked_fill(~legal, -torch.inf),
        )
