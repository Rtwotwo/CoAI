"""Masked latent video prediction with a momentum teacher.

Tubelet IDs follow (time, row, column) order with column varying fastest.
The online attention layers see only context tokens. A separate teacher
encodes the complete clip and supplies normalized targets without gradients.
See https://arxiv.org/abs/2404.08471 for the video prediction objective.
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ..encoder import Encoder, EncoderConfig
from .configuration_vjepa import VJEPAConfig


class VideoMask(NamedTuple):
    """Two disjoint sets of flattened tubelet IDs for each example."""

    context: Tensor
    target: Tensor

    def validate(self, batch: int, size: int, device: torch.device) -> None:
        """Subsets may leave patches unused. Repeated IDs would bias the loss."""
        for ids in self:
            if ids.ndim != 2 or ids.size(0) != batch or ids.dtype != torch.long or not ids.numel():
                raise ValueError("Mask IDs must be nonempty int64 rows")
            if ids.device != device or ((ids < 0) | (ids >= size)).any():
                raise ValueError("Masks must lie on the clip device and reference valid tubelets")
        ordered = torch.cat(self, dim=1).sort(dim=1).values
        if (ordered.diff(dim=1) == 0).any():
            raise ValueError("Context and target must contain unique disjoint indices")


class VideoPrediction(NamedTuple):
    loss: Tensor
    predicted: Tensor
    target: Tensor
    mask: VideoMask


def sample_tube_mask(
    batch: int,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    *,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> VideoMask:
    """Sample one contiguous cuboid per sequence and retain its complement.

    A full temporal block hides an entire spatial tube. A shorter block
    retains observations from other time steps at the same position.
    All rows contain exactly the same number of targets, avoiding padding.
    """
    if len(grid) != 3 or len(block) != 3 or any(type(n) is not int or n <= 0 for n in (batch, *grid, *block)):
        raise ValueError("Expected positive batch and three-dimensional geometry")
    if any(b > n for b, n in zip(block, grid)) or tuple(block) == tuple(grid):
        raise ValueError("Target block must fit and leave some context")
    axes = [torch.arange(n, device=device) for n in grid]
    positions = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    corner = torch.stack([
        torch.randint(n - b + 1, (batch,), device=device, generator=generator)
        for b, n in zip(block, grid)
    ], dim=1)
    relative = positions[None] - corner[:, None]
    inside = ((relative >= 0) & (relative < positions.new_tensor(block))).all(-1)
    ids = torch.arange(positions.size(0), device=device).expand(batch, -1)
    return VideoMask(ids[~inside].view(batch, -1), ids[inside].view(batch, -1))


def _positions(grid: tuple[int, int, int], dim: int, reference: Tensor) -> Tensor:
    """Factorized sinusoids over temporal, vertical and horizontal coordinates."""
    axes = [torch.arange(n, device=reference.device) for n in grid]
    pairs = dim // 6
    inverse = 10000. ** (-torch.arange(pairs, device=reference.device).float() / pairs)
    features = []
    for coord in torch.meshgrid(*axes, indexing="ij"):
        phases = coord.reshape(-1, 1).float() * inverse
        features.extend((phases.sin(), phases.cos()))
    encoded = torch.cat(features, dim=-1)
    return F.pad(encoded, (0, dim - encoded.size(-1))).to(reference.dtype)


def _gather(sequence: Tensor, ids: Tensor) -> Tensor:
    return sequence.gather(1, ids[..., None].expand(-1, -1, sequence.size(-1)))


class VJEPAModel(PreTrainedModel):
    """Video backbone. A single image is supported when tubelet_size is one."""

    config_class = VJEPAConfig

    def __init__(self, config: VJEPAConfig):
        super().__init__(config)
        shape = (config.tubelet_size, config.patch_size, config.patch_size)
        self.patch = nn.Conv3d(config.channels, config.dim, kernel_size=shape, stride=shape)
        self.encoder = Encoder(EncoderConfig(
            dim=config.dim, heads=config.heads, layers=config.layers, hidden_dim=config.hidden_dim,
        ))

    def grid(self, clip: Tensor) -> tuple[int, int, int]:
        if clip.ndim == 4:
            clip = clip.unsqueeze(1)
        if clip.ndim != 5 or not clip.numel() or clip.size(2) != self.config.channels:
            raise ValueError("Expected video [B,T,C,H,W] or image [B,C,H,W]")
        time, height, width = clip.size(1), clip.size(3), clip.size(4)
        step, side = self.config.tubelet_size, self.config.patch_size
        if time % step or height % side or width % side:
            raise ValueError("Video dimensions must tile into complete tubelets")
        return time // step, height // side, width // side

    def forward(self, clip: Tensor, context: Tensor | None = None) -> Tensor:
        """Extract dense video features or encode a selected context only."""
        grid = self.grid(clip)
        if clip.ndim == 4:
            clip = clip.unsqueeze(1)
        features = self.patch(clip.transpose(1, 2)).flatten(2).transpose(1, 2)
        tokens = features + _positions(grid, self.config.dim, features)
        if context is not None:
            if (context.ndim != 2 or context.size(0) != clip.size(0) or context.dtype != torch.long
                    or not context.numel() or context.device != clip.device
                    or ((context < 0) | (context >= tokens.size(1))).any()):
                raise ValueError("Invalid context token indices")
            # Non-overlapping patch projections prevent hidden pixel leakage.
            tokens = _gather(tokens, context)
        return self.encoder(tokens)


class VJEPAForPreTraining(PreTrainedModel):
    """Joint embedding prediction with an explicitly updated target network."""

    config_class = VJEPAConfig

    def __init__(self, config: VJEPAConfig):
        super().__init__(config)
        self.online = VJEPAModel(config)
        self.teacher = deepcopy(self.online).requires_grad_(False).eval()
        self.mask_token = nn.Parameter(torch.empty(1, 1, config.predictor_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.project = nn.Linear(config.dim, config.predictor_dim)
        self.predictor = Encoder(EncoderConfig(
            dim=config.predictor_dim, heads=config.predictor_heads,
            layers=config.predictor_layers, hidden_dim=4 * config.predictor_dim,
        ))
        self.output = nn.Linear(config.predictor_dim, config.dim)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum: float | None = None) -> None:
        """Call once after a successful optimizer step, including when accumulating gradients."""
        rate = self.config.momentum if momentum is None else momentum
        if not 0 <= rate <= 1:
            raise ValueError("Momentum must lie in [0,1]")
        for teacher, online in zip(self.teacher.parameters(), self.online.parameters(), strict=True):
            teacher.lerp_(online, 1 - rate)

    def predict(self, clip: Tensor, mask: VideoMask) -> Tensor:
        """Predict masked feature vectors without consulting the full-view teacher."""
        grid = self.online.grid(clip)
        size = grid[0] * grid[1] * grid[2]
        mask.validate(clip.size(0), size, clip.device)
        context = self.project(self.online(clip, mask.context))
        position = _positions(grid, self.config.predictor_dim, context)
        visible = context + position[mask.context]
        queries = self.mask_token.to(context.dtype) + position[mask.target]
        tokens = self.predictor(torch.cat((visible, queries), dim=1))
        return self.output(tokens[:, mask.context.size(1):])

    def forward(
        self,
        clip: Tensor,
        mask: VideoMask | None = None,
        *,
        block: tuple[int, int, int] | None = None,
        generator: torch.Generator | None = None,
    ) -> VideoPrediction:
        """Regress normalized teacher targets with a mean absolute feature error."""
        grid = self.online.grid(clip)
        if mask is not None and block is not None:
            raise ValueError("Supply either explicit indices or a block size")
        if mask is None:
            if block is None:
                block = tuple(max(1, n // 2) for n in grid)
            mask = sample_tube_mask(clip.size(0), grid, block, device=clip.device, generator=generator)
        predicted = self.predict(clip, mask)
        with torch.no_grad():
            targets = _gather(self.teacher(clip), mask.target)
            targets = F.layer_norm(targets.float(), (self.config.dim,))
        error = F.l1_loss(predicted.float(), targets)
        return VideoPrediction(error, predicted, targets, mask)

    def loss(self, clip: Tensor, mask: VideoMask | None = None, **kwargs) -> Tensor:
        return self(clip, mask, **kwargs).loss
