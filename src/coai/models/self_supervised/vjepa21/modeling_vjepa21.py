"""V-JEPA 2.1 dense feature prediction with separate image and video tokenizers."""
# V-JEPA 2.1 reference: https://arxiv.org/abs/2603.14482

from copy import deepcopy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ..vjepa import VideoMask, VideoPrediction, sample_tube_mask, sample_multiblock_video_mask
from ..vjepa.modeling_vjepa import Encoder, EncoderConfig, _gather, _positions
from .configuration_vjepa21 import VJEPA21Config


def context_weights(grid: tuple[int, int, int], mask: VideoMask, tile: int = 128) -> Tensor:
    """Weight visible tokens by inverse square root of nearest masked grid distance.

    Work in tubelet units and tile both axes to bound the distance matrix.
    A visible patch adjacent to a masked one has unit weight.
    """
    if tile < 1 or min(grid) < 1:
        raise ValueError("Expected positive grid and tile size")
    mask.validate(len(mask.context), math.prod(grid), mask.context.device)

    def coordinates(ids):
        t, hw = ids // (grid[1] * grid[2]), ids % (grid[1] * grid[2])
        return torch.stack((t, hw // grid[2], hw % grid[2]), -1).float()

    target = coordinates(mask.target)
    parts = []
    for rows in coordinates(mask.context).split(tile, 1):
        nearest = rows.new_full(rows.shape[:2], torch.inf)
        for block in target.split(tile, 1):
            distance = torch.cdist(rows, block, compute_mode="donot_use_mm_for_euclid_dist")
            nearest = torch.minimum(nearest, distance.amin(-1))
        parts.append(nearest.rsqrt())
    return torch.cat(parts, 1)


class VJEPA21Model(PreTrainedModel):
    """Expose a final feature grid or a stack of normalized intermediate features."""

    config_class = VJEPA21Config

    def __init__(self, config):
        super().__init__(config)
        p = config.patch_size
        size = config.tubelet_size, p, p
        self.image = nn.Conv2d(config.channels, config.dim, p, stride=p)
        self.video = nn.Conv3d(config.channels, config.dim, size, stride=size)
        self.modality = nn.Parameter(torch.randn(2, 1, config.dim) * 0.02)
        self.encoder = Encoder(EncoderConfig(
            dim=config.dim, layers=config.layers, heads=config.heads, hidden_dim=config.hidden_dim,
        ))

    def grid(self, x: Tensor) -> tuple[int, int, int]:
        """Images use the 2D stem. Video uses non-overlapping temporal tubelets."""
        if x.ndim not in (4, 5) or x.size(-3) != self.config.channels or not x.numel():
            raise ValueError("Expected [B,C,H,W] images or [B,T,C,H,W] clips")
        t = x.size(1) if x.ndim == 5 else 1
        step = self.config.tubelet_size if x.ndim == 5 else 1
        side = self.config.patch_size
        if t % step or x.size(-2) % side or x.size(-1) % side:
            raise ValueError("Input dimensions must tile exactly")
        return t // step, x.size(-2) // side, x.size(-1) // side

    def forward(self, x: Tensor, context: Tensor | None = None, *, all_levels=False) -> Tensor:
        grid = self.grid(x)
        video = x.ndim == 5
        features = self.video(x.transpose(1, 2)) if video else self.image(x)
        tokens = features.flatten(2).transpose(1, 2)
        tokens = tokens + _positions(grid, self.config.dim, tokens)
        if context is not None:
            if (context.ndim != 2 or len(context) != len(x) or not context.numel()
                    or context.dtype != torch.long or context.device != x.device
                    or (context < 0).any() or (context >= tokens.size(1)).any()):
                raise ValueError("Context positions must lie inside the feature grid")
            tokens = _gather(tokens, context)
        symbol = self.modality[int(video)].expand(len(x), -1, -1)
        tokens = torch.cat((symbol, tokens), 1)
        features = []
        for depth, block in enumerate(self.encoder.blocks, start=1):
            tokens = block(tokens)
            if depth in self.config.taps:
                features.append(self.encoder.norm(tokens[:, 1:]))
        return torch.stack(features, 2) if all_levels else features[-1]


class VJEPA21ForPreTraining(PreTrainedModel):
    """Fuse intermediate context features and supervise every position and depth."""

    config_class = VJEPA21Config

    def __init__(self, config):
        super().__init__(config)
        self.online = VJEPA21Model(config)
        self.teacher = deepcopy(self.online).eval().requires_grad_(False)
        width = config.predictor_dim
        channels = len(config.taps) * config.dim
        self.fusion = nn.Sequential(nn.Linear(channels, width), nn.GELU(), nn.Linear(width, width))
        self.mask_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.modality = nn.Parameter(torch.randn(2, 1, width) * 0.02)
        self.predictor = Encoder(EncoderConfig(
            dim=width, heads=config.predictor_heads, layers=config.predictor_layers, hidden_dim=4 * width,
        ))
        self.output = nn.Linear(width, channels)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=None):
        """Commit the target network and loss schedule after a successful optimizer step."""
        rate = self.config.momentum if momentum is None else momentum
        if not 0 <= rate <= 1:
            raise ValueError("Invalid teacher momentum")
        for p, q in zip(self.teacher.parameters(), self.online.parameters(), strict=True):
            p.lerp_(q, 1 - rate)
        self.updates.add_(1)

    def predict(self, x, mask):
        """Return context predictions first, then masked positions, each with all depth taps."""
        grid = self.online.grid(x)
        mask.validate(len(x), math.prod(grid), x.device)
        if mask.context.size(1) + mask.target.size(1) != math.prod(grid):
            raise ValueError("Dense prediction requires a complete partition")
        context = self.fusion(self.online(x, mask.context, all_levels=True).flatten(2))
        positions = _positions(grid, self.config.predictor_dim, context)
        symbol = self.modality[int(x.ndim == 5)].expand(len(x), -1, -1)
        tokens = torch.cat((symbol, context + positions[mask.context],
                            self.mask_token + positions[mask.target]), 1)
        return self.output(self.predictor(tokens)[:, 1:]).unflatten(-1, (len(self.config.taps), self.config.dim))

    def forward(self, x, mask=None, *, block=None, generator=None):
        """Weight the visible term by grid proximity, independently of the masked term."""
        grid = self.online.grid(x)
        if mask is not None and block is not None:
            raise ValueError("Provide a mask or a sampling block, not both")
        if mask is None:
            block = block or tuple(max(1, n // 2) for n in grid)
            mask = sample_tube_mask(len(x), grid, block, device=x.device, generator=generator)
        prediction = self.predict(x, mask)
        with torch.no_grad():
            all_features = self.teacher(x, all_levels=True).float()
            order = torch.cat((mask.context, mask.target), 1)
            target = _gather(all_features.flatten(2), order).view_as(prediction)
            target = F.layer_norm(target, (self.config.dim,))
        error = (prediction.float() - target).abs().mean((-1, -2))
        n = mask.context.size(1)
        coefficient = self.config.context_weight
        if self.config.context_warmup:
            coefficient *= min(1.0, (int(self.updates) + 1) / self.config.context_warmup)
        visible = (error[:, :n] * context_weights(grid, mask)).mean()
        loss = error[:, n:].mean() + coefficient * visible
        return VideoPrediction(loss, prediction, target, mask)

    def multiblock(self, x, *, generator=None, **options):
        """Preserve the complete partition required by dense context supervision."""
        mask = sample_multiblock_video_mask(len(x), self.online.grid(x), dense=True,
                                            device=x.device, generator=generator, **options)
        return self(x, mask)

    def loss(self, x, **kwargs):
        return self(x, **kwargs).loss
