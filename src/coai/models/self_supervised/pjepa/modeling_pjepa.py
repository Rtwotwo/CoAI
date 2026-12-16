"""P-JEPA on variable-length, segmented feature streams.

P-JEPA, https://arxiv.org/abs/2606.23256, section 3.2, equations 2-3.
Rotary position encoding, https://arxiv.org/abs/2104.09864.

Use pre-extracted frame features or the spatial mean of frozen patch
features. Use ActionPooler to train the optional supervised patch reader.
Segment boundaries must be given at inference, just as in training.
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ....nn.attention.bidirectional import clip_causal_mask
from .configuration_pjepa import PJEPAConfig


class ProceduralOutput(NamedTuple):
    """Full-size tensors for probing. Only masked positions enter the loss."""

    loss: Tensor
    predictions: Tensor
    targets: Tensor
    mask: Tensor


def _coordinates(segments: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Count valid frames from the start of each clip before hiding targets."""
    segment = segments.long().masked_fill(~valid, -1)
    previous = F.pad(segment.cummax(1).values[:, :-1], (1, 0), value=-1)
    starts = valid & (segment != previous)
    position = valid.long().cumsum(1)
    start = position.masked_fill(~starts, 0).cummax(1).values
    return segment.clamp_min(0), (position - start).masked_fill(~valid, 0)


def _rotate(x: Tensor, coordinate: Tensor) -> Tensor:
    """Apply pairwise rotations on one axis, keeping phase math in FP32."""
    channels = torch.arange(0, x.size(-1), 2, device=x.device, dtype=torch.float32)
    phase = coordinate[:, None, :, None].float() * (10000.0 ** (-channels / x.size(-1)))
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)


class ProceduralBlock(nn.Module):
    """Pre-normalized self-attention on segment and intra-segment coordinates."""

    def __init__(self, config: PJEPAConfig):
        super().__init__()
        self.heads = config.heads
        self.axis = config.rotary_width
        self.norm = nn.LayerNorm(config.dim)
        self.project = nn.Linear(config.dim, 3 * config.dim)
        self.out = nn.Linear(config.dim, config.dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(config.dim),
            nn.Linear(config.dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.dim),
        )

    def rotate(self, x, segment, frame):
        width = self.axis
        first = _rotate(x[..., :width], segment)
        second = _rotate(x[..., width:2 * width], frame)
        return torch.cat((first, second, x[..., 2 * width:]), -1)

    def forward(self, x, coordinates, allowed):
        q, k, v = self.project(self.norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        read = F.scaled_dot_product_attention(
            self.rotate(q, *coordinates), self.rotate(k, *coordinates), v, attn_mask=allowed
        )
        x = x + self.out(read.transpose(1, 2).flatten(2))
        return x + self.mlp(x)


class ProceduralStack(nn.Module):
    """Protect padded rows from all-masked softmax, then zero their outputs."""

    def __init__(self, config, depth):
        super().__init__()
        self.blocks = nn.ModuleList(ProceduralBlock(config) for _ in range(depth))
        self.norm = nn.LayerNorm(config.dim)

    def forward(self, x, coordinates, allowed, active):
        allowed = allowed | ~active[:, None, :, None]
        for block in self.blocks:
            x = block(x, coordinates, allowed)
        return self.norm(x).masked_fill(~active[..., None], 0)


class PJEPAModel(PreTrainedModel):
    """Clip-causal encoder for [batch, frames, features] or spatial patch sets."""

    config_class = PJEPAConfig

    def __init__(self, config: PJEPAConfig):
        super().__init__(config)
        self.project = nn.Identity() if config.input_dim == config.dim else nn.Sequential(
            nn.LayerNorm(config.input_dim), nn.Linear(config.input_dim, config.dim)
        )
        self.encoder = ProceduralStack(config, config.layers)

    def prepare(self, features, segments, valid):
        if features.ndim == 4 and features.size(2):
            features = features.mean(2)
        if features.ndim != 3 or features.size(-1) != self.config.input_dim or not features.is_floating_point():
            raise ValueError("Expected frame features or [batch, frames, patches, channels]")
        if valid is None:
            valid = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        if valid.shape != features.shape[:2] or valid.device != features.device:
            raise ValueError("Frame validity must match the input stream")
        visibility = clip_causal_mask(valid, segments)
        if not valid.any(1).all():
            raise ValueError("Empty feature stream")
        return features, valid, _coordinates(segments, valid), visibility

    def encode(self, features, active, coordinates, visibility):
        # Hidden positions are absent from the key set in every student layer.
        # Keep the original timeline so hiding a frame never shifts rotary phases.
        x = self.project(features.masked_fill(~active[..., None], 0))
        allowed = visibility & active[:, None, None, :]
        return self.encoder(x, coordinates, allowed, active)

    def forward(self, features: Tensor, segments: Tensor, *, valid: Tensor | None = None):
        """Encode complete clips. Later clips never change earlier representations."""
        return self.encode(*self.prepare(features, segments, valid))


class PJEPAForPreTraining(PreTrainedModel):
    """Predict missing procedural features using a token-causal predictor."""

    config_class = PJEPAConfig

    def __init__(self, config: PJEPAConfig):
        super().__init__(config)
        self.student = PJEPAModel(config)
        self.teacher = deepcopy(self.student).requires_grad_(False).eval()
        self.predictor = ProceduralStack(config, config.predictor_layers)
        self.mask_token = nn.Parameter(torch.empty(config.dim))
        nn.init.normal_(self.mask_token, std=.02)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=None):
        """Call once after each successful student optimizer step."""
        rate = self.config.momentum if momentum is None else momentum
        if not 0 <= rate <= 1:
            raise ValueError("EMA rate must be in [0, 1]")
        for target, current in zip(self.teacher.parameters(), self.student.parameters(), strict=True):
            target.lerp_(current, 1 - rate)

    def _select(self, valid, generator):
        count = valid.sum(1, keepdim=True)
        amount = (count * self.config.mask_ratio).round().long().clamp_min(1).minimum(count - 1)
        order = torch.rand(valid.shape, device=valid.device, generator=generator).masked_fill(~valid, 2.)
        return order.argsort(1).argsort(1) < amount

    def forward(self, features, segments, *, valid=None, mask=None, generator=None):
        """Apply target-only L1 prediction with a detached full-stream teacher."""
        x, valid, coordinates, allowed = self.student.prepare(features, segments, valid)
        if mask is None:
            mask = self._select(valid, generator)
        if mask.dtype != torch.bool or mask.shape != valid.shape or mask.device != valid.device:
            raise ValueError("Expected boolean frame targets")
        if (mask & ~valid).any() or not (mask.any(1) & (valid & ~mask).any(1)).all():
            raise ValueError("Each stream needs visible and masked valid tokens")
        with torch.no_grad():
            targets = self.teacher.encode(x, valid, coordinates, allowed)
        visible = self.student.encode(x, valid & ~mask, coordinates, allowed)
        tokens = torch.where(mask[..., None], self.mask_token.to(visible), visible)
        index = torch.arange(valid.size(1), device=x.device)
        causal = (index[:, None] >= index[None, :]) & valid[:, None, None, :]
        prediction = self.predictor(tokens, coordinates, causal, valid)
        loss = (prediction[mask] - targets[mask]).abs().sum(-1).mean()
        return ProceduralOutput(loss, prediction, targets, mask)

    def loss(self, features, segments, **options):
        return self(features, segments, **options).loss


class ActionPooler(nn.Module):
    """Learn one feature per frame from frozen window-level patch descriptors.

    P-JEPA section 3.1: https://arxiv.org/abs/2606.23256
    Train the pooling queries with segment labels, then discard the linear
    classifier and extract a feature stream for the procedural encoder.
    Process each window independently to avoid crossing clip boundaries.
    """

    def __init__(self, dim: int, heads: int, frames: int, classes: int, *, depth: int = 2):
        super().__init__()
        from ....components.jepa import AttentiveClassifier, AttentivePooler

        self.pooler = AttentivePooler(dim, heads, queries=frames, depth=depth)
        self.head = AttentiveClassifier(dim, heads, classes)

    def forward(self, patches: Tensor, valid: Tensor | None = None):
        """Accept one detached [batch, patches, channels] window per label."""
        return self.pooler(patches.detach(), valid)

    def loss(self, patches, labels, *, valid=None):
        return self.head.loss(self(patches, valid), labels)

    @torch.no_grad()
    def extract(self, windows, *, valid=None, chunk_size=16):
        """Merge [batch, windows, patches, channels] in chronological order."""
        if windows.ndim != 4 or not windows.numel() or type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Expected complete windows and a positive chunk size")
        if valid is not None and valid.shape != windows.shape[:-1]:
            raise ValueError("Mask must align with all input patches")
        flat = windows.flatten(0, 1)
        mask = valid.flatten(0, 1) if valid is not None else None
        outputs = []
        for start in range(0, len(flat), chunk_size):
            part = slice(start, start + chunk_size)
            outputs.append(self(flat[part], None if mask is None else mask[part]))
        return torch.cat(outputs).reshape(len(windows), -1, windows.size(-1))
