"""Variable-resolution vision tower and intermediate feature mergers.

Qwen3-VL technical report https://arxiv.org/abs/2511.21631
Parameter names follow Transformers v4.57.3 for direct tensor interchange.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py

The tower consumes packed patches. Attention is bidirectional within
one temporal patch group. Splitting by frame prevents cross-example
leakage without materializing a quadratic block-diagonal mask.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .configuration_qwen3_vl import Qwen3VLVisionConfig
from .position import Grid, read_grid


class VisualFeatures(NamedTuple):
    """One row per compressed visual token in prompt order within a modality."""

    embeddings: Tensor
    residuals: tuple[Tensor, ...]


class Qwen3VLPatchEmbed(nn.Module):
    """Project each complete spatiotemporal patch with its native 3D kernel."""

    def __init__(self, config: Qwen3VLVisionConfig):
        super().__init__()
        self.shape = (config.in_channels, config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, self.shape[1:], stride=self.shape[1:])

    def forward(self, pixels: Tensor) -> Tensor:
        patches = pixels.to(self.proj.weight.dtype).reshape(-1, *self.shape)
        return self.proj(patches).flatten(1)


class Qwen3VLPatchMerger(nn.Module):
    """Map each spatial neighborhood to a single language-width vector.

    The terminal merger normalizes individual patch vectors. DeepStack
    projections normalize the combined cell so their LayerNorm parameters
    have a different width. Both variants preserve the input cell order.
    """

    def __init__(self, config: Qwen3VLVisionConfig, *, normalize_cell: bool):
        super().__init__()
        self.width = config.hidden_size * config.spatial_merge_size ** 2
        self.normalize_cell = normalize_cell
        self.norm = nn.LayerNorm(self.width if normalize_cell else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.width, self.width)
        self.linear_fc2 = nn.Linear(self.width, config.out_hidden_size)

    def forward(self, states: Tensor) -> Tensor:
        if self.normalize_cell:
            states = states.reshape(-1, self.width)
        merged = self.norm(states).reshape(-1, self.width)
        return self.linear_fc2(F.gelu(self.linear_fc1(merged)))


def _apply_spatial_rotation(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    left, right = x.float().chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x.float() * cosine + rotated * sine).to(x.dtype)


class Qwen3VLVisionAttention(nn.Module):
    """Unpadded per-frame attention with a fused QKV projection and 2D RoPE."""

    def __init__(self, config: Qwen3VLVisionConfig, backend: str):
        super().__init__()
        self.heads = config.num_heads
        self.backend = backend
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, states: Tensor, phases, sizes: tuple[int, ...]) -> Tensor:
        q, k, v = self.qkv(states).reshape(len(states), 3, self.heads, -1).permute(1, 2, 0, 3)
        q = _apply_spatial_rotation(q, *phases)
        k = _apply_spatial_rotation(k, *phases)
        frames = []
        for q_i, k_i, v_i in zip(*(x.split(sizes, dim=1) for x in (q, k, v))):
            if self.backend == "sdpa":
                update = F.scaled_dot_product_attention(
                    q_i[None], k_i[None], v_i[None], is_causal=False,
                )[0]
            else:
                scores = (q_i @ k_i.transpose(-1, -2)) * q_i.size(-1) ** -0.5
                update = scores.float().softmax(-1).to(v_i.dtype) @ v_i
            frames.append(update.transpose(0, 1).flatten(1))
        return self.proj(torch.cat(frames))


class Qwen3VLVisionMLP(nn.Module):
    """Two linear projections with the checkpoint's selected activation."""

    def __init__(self, config: Qwen3VLVisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = config.hidden_act

    def forward(self, x: Tensor) -> Tensor:
        x = self.linear_fc1(x)
        if self.activation == "silu":
            x = F.silu(x)
        else:
            x = F.gelu(x, approximate="tanh" if self.activation == "gelu_pytorch_tanh" else "none")
        return self.linear_fc2(x)


class Qwen3VLVisionBlock(nn.Module):
    """Pre-normalized visual self-attention and a position-wise feed-forward path."""

    def __init__(self, config: Qwen3VLVisionConfig, backend: str):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config, backend)
        self.mlp = Qwen3VLVisionMLP(config)

    def forward(self, states: Tensor, phases, sizes: tuple[int, ...]) -> Tensor:
        states = states + self.attn(self.norm1(states), phases, sizes)
        return states + self.mlp(self.norm2(states))


class Qwen3VLVisionModel(nn.Module):
    """Encode a flattened batch of normalized image or video patches."""

    def __init__(self, config: Qwen3VLVisionConfig, *, backend: str = "sdpa", checkpointing: bool = False):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = checkpointing
        self.patch_embed = Qwen3VLPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = nn.ModuleList(Qwen3VLVisionBlock(config, backend) for _ in range(config.depth))
        self.merger = Qwen3VLPatchMerger(config, normalize_cell=False)
        self.deepstack_merger_list = nn.ModuleList(
            Qwen3VLPatchMerger(config, normalize_cell=True) for _ in config.deepstack_visual_indexes
        )

    def _geometry(self, grids: list[Grid]):
        """Resample learned positions and rotate queries in matching cell order.

        Aligning corners places the first and last patches on the endpoints
        of the original square table. Each frame reuses the spatial grid.
        Temporal sequence information enters through timestamp text tokens.
        """
        cfg, table = self.config, self.pos_embed.weight
        side = math.isqrt(cfg.num_position_embeddings)
        base = table.T.reshape(1, cfg.hidden_size, side, side)
        merge = cfg.spatial_merge_size
        positions, coordinates, lengths = [], [], []
        for time, height, width in grids:
            indices = torch.arange(height * width, device=table.device)
            layout = indices.view(height // merge, merge, width // merge, merge)
            order = layout.transpose(1, 2).reshape(-1)
            sampled = F.interpolate(base, size=(height, width), mode="bilinear", align_corners=True)
            vectors = sampled.flatten(2)[0].T.index_select(0, order)
            positions.append(vectors.repeat(time, 1))
            coordinates.append(torch.stack((order // width, order % width), 1).repeat(time, 1))
            lengths.extend([height * width] * time)
        pairs = cfg.hidden_size // cfg.num_heads // 4
        power = torch.arange(pairs, device=table.device, dtype=torch.float32) / pairs
        axes = torch.cat(coordinates).float().unsqueeze(-1) * (1. / (10000. ** power))
        phase = axes.flatten(1).repeat(1, 2)
        return torch.cat(positions), (phase.cos(), phase.sin()), tuple(lengths)

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> VisualFeatures:
        grids = read_grid(grid_thw, self.config.spatial_merge_size, image=False)
        expected = sum(t * h * w for t, h, w in grids)
        if (not grids or pixel_values.shape != (expected, self.config.patch_width)
                or not pixel_values.is_floating_point() or pixel_values.device != self.pos_embed.weight.device):
            raise ValueError("Packed pixels must match the vision grid, patch width and device")
        states = self.patch_embed(pixel_values)
        absolute, phases, sizes = self._geometry(grids)
        states = states + absolute.to(states.dtype)
        residuals = []
        for index, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                states = checkpoint(block, states, phases, sizes, use_reentrant=False)
            else:
                states = block(states, phases, sizes)
            if index in self.config.deepstack_visual_indexes:
                merge = self.deepstack_merger_list[len(residuals)]
                residuals.append(merge(states))
        return VisualFeatures(self.merger(states), tuple(residuals))
