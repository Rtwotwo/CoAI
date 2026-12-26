"""Idefics3 patch attention, fractional position buckets and spatial connector.

https://arxiv.org/abs/2408.12637
https://arxiv.org/abs/2307.06304
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .configuration_idefics3 import Idefics3Config, Idefics3VisionConfig


class Idefics3VisionOutput(NamedTuple):
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Idefics3VisionEmbeddings(nn.Module):
    """Map each image's visible rectangle into the pretrained square table."""

    def __init__(self, config):
        super().__init__()
        patch = config.patch_size
        self.side = config.image_size // patch
        self.patch_embedding = nn.Conv2d(config.num_channels, config.hidden_size, patch, stride=patch)
        self.position_embedding = nn.Embedding(self.side ** 2, config.hidden_size)

    def forward(self, pixels, mask):
        patches = self.patch_embedding(pixels).flatten(2).transpose(1, 2)
        heights, widths = mask[:, :, 0].sum(1), mask[:, 0].sum(1)
        y = torch.arange(mask.size(1), device=mask.device)[None, :]
        x = torch.arange(mask.size(2), device=mask.device)[None, :]
        rectangle = (y < heights[:, None])[:, :, None] & (x < widths[:, None])[:, None, :]
        if not (heights * widths).all() or not torch.equal(mask, rectangle):
            raise ValueError("Each image needs a nonempty top-left rectangle of valid patches")
        boundaries = torch.arange(1 / self.side, 1., 1 / self.side, device=mask.device)

        def buckets(indices, lengths):
            # The reference nudges exact interior boundaries toward the lower bucket.
            coords = indices.to(pixels.dtype) / lengths[:, None] * (1 - 1e-6)
            return torch.bucketize(coords, boundaries, right=True)

        rows = buckets(y, heights)
        cols = buckets(x, widths)
        ids = (rows[:, :, None] * self.side + cols[:, None, :]).masked_fill(~mask, 0)
        return patches + self.position_embedding(ids.flatten(1))


class Idefics3VisionAttention(nn.Module):
    """Bidirectional attention over valid keys, retaining all query positions."""

    def __init__(self, config, backend):
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = width // self.heads
        self.backend = backend
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, states, valid, output_attentions):
        def project(layer):
            return layer(states).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        dropout = self.dropout if self.training else 0.
        weights = None
        if self.backend == "sdpa" and not output_attentions:
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=valid, dropout_p=dropout)
        else:
            scores = (q @ k.transpose(-1, -2)) * self.head_dim ** -0.5
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
            weights = F.dropout(weights, p=dropout, training=self.training)
            mixed = weights @ v
        return self.out_proj(mixed.transpose(1, 2).flatten(2)), weights


class Idefics3VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = {
            "gelu_pytorch_tanh": nn.GELU(approximate="tanh"), "gelu": nn.GELU(),
            "relu": nn.ReLU(), "silu": nn.SiLU(),
        }[config.hidden_act]

    def forward(self, states):
        return self.fc2(self.activation(self.fc1(states)))


class Idefics3EncoderLayer(nn.Module):
    def __init__(self, config, backend):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = Idefics3VisionAttention(config, backend)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Idefics3VisionMLP(config)

    def forward(self, states, valid, output_attentions):
        update, weights = self.self_attn(self.layer_norm1(states), valid, output_attentions)
        states = states + update
        return states + self.mlp(self.layer_norm2(states)), weights


class Idefics3Encoder(nn.Module):
    def __init__(self, config, backend, gradient_checkpointing):
        super().__init__()
        self.layers = nn.ModuleList(
            Idefics3EncoderLayer(config, backend) for _ in range(config.num_hidden_layers)
        )
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, states, valid, output_hidden_states, output_attentions):
        history, weights = [], []
        for layer in self.layers:
            if output_hidden_states:
                history.append(states)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                states, probs = checkpoint(layer, states, valid, output_attentions, use_reentrant=False)
            else:
                states, probs = layer(states, valid, output_attentions)
            if output_attentions:
                weights.append(probs)
        if output_hidden_states:
            history.append(states)
        return states, tuple(history), tuple(weights)


class Idefics3VisionTransformer(nn.Module):
    """Encode a packed batch of real images, before the spatial merge."""

    def __init__(self, config: Idefics3VisionConfig, *, attention_backend="sdpa", gradient_checkpointing=False):
        super().__init__()
        self.config = config
        self.embeddings = Idefics3VisionEmbeddings(config)
        self.encoder = Idefics3Encoder(config, attention_backend, gradient_checkpointing)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, pixel_values: Tensor, patch_attention_mask: Tensor | None = None, *,
                output_hidden_states=False, output_attentions=False) -> Idefics3VisionOutput:
        patch = self.config.patch_size
        if (pixel_values.ndim != 4 or pixel_values.size(1) != self.config.num_channels
                or min(pixel_values.shape[2:]) < patch or not pixel_values.is_floating_point()):
            raise ValueError("Expected normalized images [images, channels, height, width]")
        shape = (len(pixel_values), pixel_values.size(2) // patch, pixel_values.size(3) // patch)
        mask = patch_attention_mask
        if mask is None:
            mask = torch.ones(shape, dtype=torch.bool, device=pixel_values.device)
        elif mask.shape != shape or mask.dtype != torch.bool or mask.device != pixel_values.device:
            raise ValueError("Expected a boolean patch mask on the image device")
        pixels = pixel_values.to(self.embeddings.patch_embedding.weight.dtype)
        states = self.embeddings(pixels, mask)
        states, history, attention = self.encoder(
            states, mask.flatten(1)[:, None, None, :], output_hidden_states, output_attentions,
        )
        return Idefics3VisionOutput(self.post_layernorm(states), history, attention)


class Idefics3SimpleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.vision_config.hidden_size * config.scale_factor ** 2
        self.proj = nn.Linear(width, config.text_config.hidden_size, bias=False)
        nn.init.normal_(self.proj.weight, std=config.text_config.initializer_range)

    def forward(self, blocks):
        return self.proj(blocks)


class Idefics3Connector(nn.Module):
    """Gather local patch blocks in row, column, channel order before projection."""

    def __init__(self, config: Idefics3Config):
        super().__init__()
        self.scale_factor = config.scale_factor
        self.modality_projection = Idefics3SimpleMLP(config)

    @staticmethod
    def pixel_shuffle(states: Tensor, scale_factor: int = 2) -> Tensor:
        batch, length, channels = states.shape
        side = math.isqrt(length)
        if side * side != length or side % scale_factor:
            raise ValueError("The spatial merge needs a square grid divisible by scale_factor")
        size = side // scale_factor
        blocks = states.reshape(batch, size, scale_factor, size, scale_factor, channels)
        return blocks.transpose(2, 3).reshape(batch, size ** 2, channels * scale_factor ** 2)

    def forward(self, states):
        return self.modality_projection(self.pixel_shuffle(states, self.scale_factor))
