"""Tiled Llama 3.2 visual encoder with local feature taps and a gated global stack.

Sources
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py

An image is an independent encoder batch item. A row may contain several
images. Only the subsequent language cross-attention mixes those images.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .configuration_mllama import MllamaConfig, MllamaVisionConfig


def validate_tiles(
    pixels: Tensor, ids: Tensor, mask: Tensor, config: MllamaVisionConfig,
) -> Tensor:
    """Resolve active tiles, accepting the upstream dummy first tile on absent images."""
    if (pixels.ndim != 6 or not pixels.numel() or not pixels.is_floating_point()
            or pixels.shape[2:] != (config.max_num_tiles, config.num_channels, config.image_size, config.image_size)):
        raise ValueError("Expected packed tiles [batch, images, tiles, channels, size, size]")
    if (ids.shape != pixels.shape[:2] or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != pixels.device or mask.device != pixels.device or mask.shape != pixels.shape[:3]
            or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError("Invalid aspect ratio IDs or tile mask")
    sizes = [0] + [h * w for h, w in config.supported_aspect_ratios]
    if ((ids < 0) | (ids >= len(sizes))).any():
        raise ValueError("Unknown aspect ratio ID")
    counts = ids.new_tensor(sizes)[ids.long()]
    positions = torch.arange(config.max_num_tiles, device=ids.device)
    expected = positions < counts[..., None]
    dummy = (positions == 0) & (ids[..., None] == 0)
    if not torch.equal(mask.bool() & ~dummy, expected):
        raise ValueError("Active tiles disagree with the aspect ratio table")
    return expected


class TileEmbedding(nn.Module):
    """Learn a separate residual for each tile slot of each supported grid."""

    def __init__(self, config):
        super().__init__()
        self.tiles = config.max_num_tiles
        self.embedding = nn.Embedding(len(config.supported_aspect_ratios) + 1, self.tiles * config.hidden_size)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, states, ratio):
        delta = self.embedding(ratio).view(len(states), self.tiles, 1, states.size(-1))
        return states + self.gate.tanh() * delta


class TilePositionEmbedding(nn.Module):
    """Blend a patch table shared across tiles with grid-dependent positions."""

    def __init__(self, config):
        super().__init__()
        size, dim = config.patches_per_tile, config.hidden_size
        self.gate = nn.Parameter(torch.zeros(1))
        self.embedding = nn.Parameter(torch.randn(size, dim) * dim ** -0.5)
        self.tile_embedding = nn.Embedding(
            len(config.supported_aspect_ratios) + 1, config.max_num_tiles * size * dim,
        )

    def forward(self, states, ratio):
        gate = self.gate.tanh()
        local = self.embedding * (1. - gate)
        global_positions = self.tile_embedding(ratio).view_as(states)
        return states + local + gate * global_positions


class VisionAttention(nn.Module):
    """Full attention over the patch sequence of one tiled image."""

    def __init__(self, config, backend):
        super().__init__()
        dim = config.hidden_size
        self.heads = config.num_attention_heads
        self.width = dim // self.heads
        self.backend = backend
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, allowance):
        def project(layer):
            return layer(x).unflatten(-1, (self.heads, self.width)).transpose(1, 2)

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        if self.backend == "sdpa":
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=allowance)
        else:
            logits = (q @ k.transpose(-2, -1)) * self.width ** -0.5
            logits = logits.masked_fill(~allowance, torch.finfo(logits.dtype).min)
            weights = F.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
            mixed = weights @ v
        return self.o_proj(mixed.transpose(1, 2).flatten(2))


class VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class VisionBlock(nn.Module):
    """The second stage uses independent tanh gates on both residual branches."""

    def __init__(self, config, backend, gated):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = VisionAttention(config, backend)
        self.mlp = VisionMLP(config)
        self.gated = gated
        if gated:
            self.gate_attn = nn.Parameter(torch.full((1,), math.pi / 4))
            self.gate_ffn = nn.Parameter(torch.full((1,), math.pi / 4))

    def forward(self, x, allowance):
        update = self.self_attn(self.input_layernorm(x), allowance)
        x = x + (self.gate_attn.tanh() * update if self.gated else update)
        update = self.mlp(self.post_attention_layernorm(x))
        return x + (self.gate_ffn.tanh() * update if self.gated else update)


class VisionStack(nn.Module):
    """Collect just the requested local states while running the transformer."""

    def __init__(self, config, *, gated):
        super().__init__()
        vision = config.vision_config
        depth = vision.num_global_layers if gated else vision.num_hidden_layers
        self.layers = nn.ModuleList(
            VisionBlock(vision, config.attention_backend, gated) for _ in range(depth)
        )
        self.taps = () if gated else vision.intermediate_layers_indices
        self.recompute = config.gradient_checkpointing

    def forward(self, x, allowance):
        taps = []
        for index, layer in enumerate(self.layers):
            if self.recompute and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, allowance, use_reentrant=False)
            else:
                x = layer(x, allowance)
            # Transformers 4.57.3 records the output of each zero-based
            # encoder block. There is no extra entry for the patch input.
            if index in self.taps:
                taps.append(x)
        return x, taps


class MllamaVisionModel(nn.Module):
    """Encode patches and CLS summaries with explicit tile and patch coordinates.

    The local and global stacks consume sequences padded to a multiple of
    eight patches per tile. The upstream encoder masks pairs where *both*
    slots are padding. Keep the same reduction for checkpoint fidelity.
    Absent image pixels are cleared before projection. Invalid tiles are
    removed from decoder memory only after the full vision pass.
    """

    def __init__(self, config: MllamaConfig):
        super().__init__()
        v = self.config = config.vision_config
        self.patch_embedding = nn.Conv2d(
            v.num_channels, v.hidden_size, kernel_size=v.patch_size, stride=v.patch_size, bias=False,
        )
        self.class_embedding = nn.Parameter(torch.randn(v.hidden_size) * v.hidden_size ** -0.5)
        self.pre_tile_positional_embedding = TileEmbedding(v)
        self.gated_positional_embedding = TilePositionEmbedding(v)
        self.post_tile_positional_embedding = TileEmbedding(v)
        self.layernorm_pre = nn.LayerNorm(v.hidden_size)
        self.layernorm_post = nn.LayerNorm(v.hidden_size)
        self.transformer = VisionStack(config, gated=False)
        self.global_transformer = VisionStack(config, gated=True)

    def forward(self, pixel_values: Tensor, aspect_ratio_ids: Tensor, aspect_ratio_mask: Tensor) -> Tensor:
        """Return [batch, images, tiles, patches including CLS, feature width]."""
        valid = validate_tiles(pixel_values, aspect_ratio_ids, aspect_ratio_mask, self.config)
        b, images, tiles = valid.shape
        width = self.config.hidden_size
        patches = self.config.patches_per_tile
        ratios = aspect_ratio_ids.flatten()
        pixels = pixel_values.masked_fill(~valid[..., None, None, None], 0)
        embedded = self.patch_embedding(pixels.flatten(0, 2).to(self.patch_embedding.weight.dtype))
        x = embedded.flatten(2).transpose(1, 2).reshape(b * images, tiles, patches - 1, width)
        x = self.pre_tile_positional_embedding(x, ratios)
        cls = self.class_embedding.view(1, 1, 1, width).expand(b * images, tiles, 1, width)
        x = self.gated_positional_embedding(torch.cat((cls, x), dim=2), ratios)
        x = self.layernorm_pre(x)
        stride = ((patches + 7) // 8) * 8
        x = F.pad(x, (0, 0, 0, stride - patches)).flatten(1, 2)
        slots = torch.arange(stride, device=x.device) < patches
        live = valid.flatten(0, 1).clone()
        # A missing image still occupies its rectangular batch slot. Match
        # the reference dummy tile there to avoid empty softmax rows.
        live[:, 0] = True
        real = (live[..., None] & slots).flatten(1, 2)
        allowance = real[:, None, None, :] | real[:, None, :, None]
        x, taps = self.transformer(x, allowance)
        x = self.layernorm_post(x).unflatten(1, (tiles, stride))
        x = self.post_tile_positional_embedding(x, ratios)
        x, _ = self.global_transformer(x.flatten(1, 2), allowance)

        def remove_padding(states):
            shaped = states.reshape(b, images, tiles, stride, -1)
            return shaped[:, :, :, :patches]

        # Channels precede depth in the public multimodal projector layout.
        tapped = torch.stack(taps, dim=-1).flatten(-2)
        return torch.cat((remove_padding(x), remove_padding(tapped)), dim=-1)
