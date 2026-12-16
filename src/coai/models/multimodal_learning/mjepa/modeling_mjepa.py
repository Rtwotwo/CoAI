"""MJEPA audio-visual representation learning with three modes and nine losses.

References:
    MJEPA, sections 3-4, https://arxiv.org/abs/2606.25225
    Official project: https://github.com/facebookresearch/MJEPA

CoAI uses factorized position tables, configurable intermediate depths and
uniform patch masking by default. Pass explicit masks for structured regions.
Spectrogram construction, resampling and clip synchronization are caller tasks.
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from .configuration_mjepa import MJEPAConfig


class MultimodalOutput(NamedTuple):
    loss: Tensor
    losses: dict[str, Tensor]
    representations: dict[str, Tensor]


class PatchStream(NamedTuple):
    content: Tensor
    location: Tensor


class PatchProjection(nn.Module):
    """Non-overlapping convolutional patches with an independent table per axis."""

    def __init__(self, config, audio):
        super().__init__()
        d = config.dim
        if audio:
            self.conv = nn.Conv2d(1, d, config.audio_patch, stride=config.audio_patch)
        else:
            sizes = (config.tubelet, config.video_patch, config.video_patch)
            self.conv = nn.Conv3d(config.video_channels, d, sizes, stride=sizes)
        self.axes = nn.ParameterList(
            nn.Parameter(0.02 * torch.randn(config.max_axis, d)) for _ in self.conv.kernel_size
        )
        self.modality = nn.Parameter(torch.randn(1, 1, d) * 0.02)

    def forward(self, data):
        dims = self.conv.kernel_size
        if data.ndim != len(dims) + 2 or not data.numel() or data.size(1) != self.conv.in_channels:
            raise ValueError("Incorrect modality geometry")
        if any(size % step for size, step in zip(data.shape[2:], dims)):
            raise ValueError("Inputs must tile exactly into non-overlapping patches")
        patches = self.conv(data)
        grid = patches.shape[2:]
        if max(grid) > self.axes[0].size(0):
            raise ValueError("Input exceeds a positional table")
        positions = 0
        for index, (table, side) in enumerate(zip(self.axes, grid)):
            shape = [1] * len(grid)
            shape[index] = side
            positions = positions + table[:side].view(*shape, -1)
        location = self.modality + positions.reshape(1, -1, patches.size(1))
        return PatchStream(patches.flatten(2).transpose(1, 2), location.expand(data.size(0), -1, -1))


def _block(config):
    return nn.TransformerEncoderLayer(
        config.dim, config.heads, config.hidden_dim, dropout=0.0,
        activation="gelu", batch_first=True, norm_first=True,
    )


def _select(x, mask):
    """Pack rows with equal numbers of selected patches into a dense batch."""
    return x[mask].view(x.size(0), -1, x.size(-1))


class MJEPAModel(PreTrainedModel):
    """One encoder handles audio, video and the concatenated multimodal stream."""

    config_class = MJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        self.audio = PatchProjection(config, True)
        self.video = PatchProjection(config, False)
        self.layers = nn.ModuleList(_block(config) for _ in range(config.layers))

    def tokenize(self, audio=None, video=None):
        if video is None and audio is None:
            raise ValueError("Provide an audio or video input")
        streams = {}
        if audio is not None:
            streams["a"] = self.audio(audio)
        if video is not None:
            if video.ndim != 5:
                raise ValueError("Expected [batch, time, channels, height, width]")
            streams["v"] = self.video(video.transpose(1, 2))
        if len(streams) == 2:
            if audio.size(0) != video.size(0):
                raise ValueError("The paired batch sizes must match")
            streams["av"] = PatchStream(*(torch.cat(pair, 1) for pair in zip(streams["a"], streams["v"])))
        return streams

    def encode(self, stream: PatchStream, *, visible=None):
        x = stream.content + stream.location
        if visible is not None:
            x = _select(x, visible)
        features = []
        for index, layer in enumerate(self.layers, 1):
            x = layer(x)
            if index in self.config.targets:
                features.append(F.layer_norm(x, (self.config.dim,)))
        return torch.cat(features, -1)

    def forward(self, audio=None, video=None):
        """Return final-layer patch features of the supplied mode."""
        streams = self.tokenize(audio, video)
        return self.encode(streams[next(reversed(streams))])[..., -self.config.dim:]


class MJEPAForPreTraining(PreTrainedModel):
    """EMA targets, shared masked prediction and direction-specific alignment."""

    config_class = MJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        d = config.dim
        fused = d * len(config.targets)
        self.model = MJEPAModel(config)
        self.teacher = deepcopy(self.model).requires_grad_(False).eval()
        self.reduce = nn.Linear(fused, d)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.predictor = nn.Sequential(*[_block(config) for _ in range(config.predictor_layers)],
                                       nn.LayerNorm(d), nn.Linear(d, fused))
        modes = ("a", "v", "av")
        self.cross = nn.ModuleDict({
            f"{src}_to_{dst}": nn.Sequential(nn.Linear(d, config.hidden_dim), nn.GELU(),
                                             nn.Linear(config.hidden_dim, d))
            for src in modes for dst in modes if src != dst
        })
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=None):
        """Update exactly once after a successful optimizer step."""
        momentum = self.config.momentum if momentum is None else momentum
        if not 0 <= momentum <= 1:
            raise ValueError("Expected EMA momentum in [0,1]")
        for target, source in zip(self.teacher.parameters(), self.model.parameters(), strict=True):
            target.lerp_(source, 1 - momentum)
        self.updates.add_(1)

    def _mask(self, stream, supplied, generator):
        b, n = stream.content.shape[:2]
        if n < 2:
            raise ValueError("At least two patches per modality are required")
        if supplied is None:
            count = min(n - 1, max(1, round(n * self.config.mask_ratio)))
            noise = torch.rand(b, n, device=stream.content.device, generator=generator)
            return noise.argsort(1) < count
        if supplied.shape != (b, n) or supplied.dtype != torch.bool or supplied.device != stream.content.device:
            raise ValueError("Provide a boolean target mask aligned to each patch sequence")
        count = supplied.sum(1)
        if not 0 < count[0] < n or not (count == count[0]).all():
            raise ValueError("Mask an equal nonzero proper subset in every row")
        return supplied

    def forward(self, audio=None, video=None, *, audio_mask=None, video_mask=None, generator=None):
        """Sum available L1 objectives. A single modality uses just its intra loss."""
        if (audio is None and audio_mask is not None) or (video is None and video_mask is not None):
            raise ValueError("Unexpected mask for an absent input")
        streams = self.model.tokenize(audio, video)
        with torch.no_grad():
            full = self.teacher.tokenize(audio, video)
            targets = {mode: self.teacher.encode(stream) for mode, stream in full.items()}
        masks = {}
        for mode, supplied in (("a", audio_mask), ("v", video_mask)):
            if mode in streams:
                masks[mode] = self._mask(streams[mode], supplied, generator)
        if "av" in streams:
            masks["av"] = torch.cat((masks["a"], masks["v"]), dim=1)
        losses, pooled = {}, {}
        for mode, stream in streams.items():
            mask = masks[mode]
            context = self.model.encode(stream, visible=~mask)
            pooled[mode] = context[..., -self.config.dim:].mean(1)
            queries = _select(stream.location, mask) + self.mask_token
            inputs = torch.cat((self.reduce(context), queries), dim=1)
            predicted = self.predictor(inputs)[:, context.size(1):]
            losses[f"{mode}_to_{mode}"] = F.l1_loss(predicted, _select(targets[mode], mask))

        for src, context in pooled.items():
            for dst, features in targets.items():
                if src != dst:
                    key = f"{src}_to_{dst}"
                    estimate = self.cross[key](context)
                    losses[key] = F.l1_loss(estimate, features[..., -self.config.dim:].mean(1))
        return MultimodalOutput(torch.stack(list(losses.values())).sum(), losses, pooled)

    def loss(self, audio=None, video=None, **options):
        return self(audio, video, **options).loss

    def structured_masks(self, audio, video, *, audio_block, video_block, generator=None):
        """Place a rectangular spectrogram mask and a spacetime tube independently.

        MJEPA, https://arxiv.org/abs/2606.25225. These masks are specified in
        patch units. Both streams use their native flattening order. The
        fused input concatenates the same masks, so a hidden token cannot
        re-enter the context through another view of its own modality.
        """
        from ...self_supervised.vjepa import sample_tube_mask

        cfg = self.config
        if audio.ndim != 4 or video.ndim != 5 or len(audio) != len(video) or audio.device != video.device:
            raise ValueError("Expected paired spectrograms and video clips on one device")
        if len(audio_block) != 2 or len(video_block) != 3:
            raise ValueError("Use [frequency,time] and [time,row,column] blocks")
        if (any(d % cfg.audio_patch for d in audio.shape[-2:]) or video.size(1) % cfg.tubelet
                or any(d % cfg.video_patch for d in video.shape[-2:])):
            raise ValueError("Inputs must tile into complete patches")

        def rectangle(grid, shape):
            ids = sample_tube_mask(len(audio), grid, shape, device=audio.device, generator=generator)
            bits = torch.zeros(len(audio), ids.context.size(1) + ids.target.size(1),
                               device=audio.device, dtype=torch.bool)
            return bits.scatter_(1, ids.target, True)

        a_grid = (1, audio.size(-2) // cfg.audio_patch, audio.size(-1) // cfg.audio_patch)
        v_grid = (video.size(1) // cfg.tubelet, video.size(-2) // cfg.video_patch, video.size(-1) // cfg.video_patch)
        return rectangle(a_grid, (1, *audio_block)), rectangle(v_grid, tuple(video_block))

    def multiblock(self, audio, video, *, audio_block, video_block, generator=None):
        """Evaluate all nine objectives with explicit time-frequency and video holes."""
        a, v = self.structured_masks(audio, video, audio_block=audio_block, video_block=video_block,
                                     generator=generator)
        return self(audio, video, audio_mask=a, video_mask=v)
