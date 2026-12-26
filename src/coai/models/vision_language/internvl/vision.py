"""Native InternVision and spatial downsampling for the HF InternVL family.

https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/model/internvl_chat/modeling_intern_vit.py
https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/model/internvl_chat/modeling_internvl_chat.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/modeling_internvl.py
"""

from collections import OrderedDict
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....nn.activations import activation_fn
from ....nn.rotary_decoder import DecoderRMSNorm
from .configuration_internvl import InternVLVisionConfig, merge_stride


def _activation(name):
    if name in ("gelu_new", "gelu_pytorch_tanh"):
        return nn.GELU(approximate="tanh")
    if name == "selu":
        return nn.SELU()
    return activation_fn(name)


class _Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.hidden_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.mask_token = nn.Parameter(torch.zeros_like(self.cls_token)) if cfg.use_mask_token else None
        self.patch_embeddings = nn.Sequential(OrderedDict(
            projection=nn.Conv2d(cfg.num_channels, width, cfg.patch_size, stride=cfg.patch_size),
        ))
        self.grid = cfg.grid_size
        self.position_embeddings = None
        if cfg.use_absolute_position_embeddings:
            self.position_embeddings = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, width))
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, pixels, masked):
        patches = self.patch_embeddings(pixels)
        height, width = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2)
        if masked is not None:
            if (self.mask_token is None or masked.dtype != torch.bool or masked.shape != tokens.shape[:2]
                    or masked.device != pixels.device):
                raise ValueError("bool_masked_pos needs an enabled mask token and one boolean per patch")
            tokens = torch.where(masked[..., None], self.mask_token, tokens)
        tokens = torch.cat((self.cls_token.expand(len(pixels), -1, -1), tokens), dim=1)
        table = self.position_embeddings
        if table is not None:
            if (height, width) != (self.grid, self.grid):
                grid = table[:, 1:].transpose(1, 2).unflatten(-1, (self.grid, self.grid))
                grid = F.interpolate(grid, (height, width), mode="bicubic", align_corners=False)
                table = torch.cat((table[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)
            tokens = tokens + table
        return self.dropout(tokens)


class _Attention(nn.Module):
    """Bidirectional tile attention with optional full-width Q/K normalization."""

    def __init__(self, cfg, backend):
        super().__init__()
        width = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.backend = backend
        self.dropout = cfg.attention_dropout
        self.q_proj = nn.Linear(width, width, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(width, width, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(width, width, bias=cfg.attention_bias)
        self.q_norm = DecoderRMSNorm(width, 1e-6) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = DecoderRMSNorm(width, 1e-6) if cfg.use_qk_norm else nn.Identity()
        self.projection_layer = nn.Linear(width, width)
        self.projection_dropout = nn.Dropout(cfg.projection_dropout)

    def forward(self, states, output_attentions):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = split(self.q_norm(self.q_proj(states)))
        k = split(self.k_norm(self.k_proj(states)))
        v = split(self.v_proj(states))
        prob = None
        if self.backend == "sdpa" and not output_attentions:
            context = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.)
        else:
            scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
            prob = F.dropout(scores.softmax(-1), self.dropout, self.training)
            context = prob @ v
        output = self.projection_layer(context.transpose(1, 2).flatten(2))
        return self.projection_dropout(output), prob


class _Block(nn.Module):
    def __init__(self, cfg, backend):
        super().__init__()
        width = cfg.hidden_size
        norm = nn.LayerNorm if cfg.norm_type == "layer_norm" else DecoderRMSNorm
        self.layernorm_before = norm(width, cfg.layer_norm_eps)
        self.attention = _Attention(cfg, backend)
        self.layernorm_after = norm(width, cfg.layer_norm_eps)
        self.mlp = nn.Sequential(OrderedDict(
            fc1=nn.Linear(width, cfg.intermediate_size),
            act=_activation(cfg.hidden_act),
            fc2=nn.Linear(cfg.intermediate_size, width),
        ))
        self.lambda_1 = nn.Parameter(torch.full((width,), float(cfg.layer_scale_init_value)))
        self.lambda_2 = nn.Parameter(torch.full((width,), float(cfg.layer_scale_init_value)))
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, states, output_attentions):
        update, weights = self.attention(self.layernorm_before(states), output_attentions)
        states = states + self.lambda_1 * update
        update = self.dropout(self.mlp(self.layernorm_after(states)))
        return states + self.lambda_2 * update, weights


class InternVLVisionOutput(NamedTuple):
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class InternVLVisionModel(nn.Module):
    """Encode each tile independently, retaining its CLS token through all layers."""

    def __init__(self, config: InternVLVisionConfig, *, attention_backend="sdpa", gradient_checkpointing=False):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = gradient_checkpointing
        self.embeddings = _Embeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            _Block(config, attention_backend) for _ in range(config.num_hidden_layers)
        )
        self.layernorm = nn.Identity() if config.use_mean_pooling else nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps,
        )
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, std=config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, pixel_values, bool_masked_pos=None, *, output_hidden_states=False, output_attentions=False):
        cfg = self.config
        if (pixel_values.ndim != 4 or not pixel_values.is_floating_point() or not pixel_values.numel()
                or pixel_values.size(1) != cfg.num_channels
                or any(d % p for d, p in zip(pixel_values.shape[-2:], cfg.patch_size))):
            raise ValueError("Expected floating NCHW tiles with whole vision patches")
        dtype = self.embeddings.patch_embeddings.projection.weight.dtype
        states = self.embeddings(pixel_values.to(dtype), bool_masked_pos)
        history, attentions = [], []
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.encoder.layer:
            if output_hidden_states:
                history.append(states)
            if recompute:
                states, weights = checkpoint(layer, states, output_attentions, use_reentrant=False)
            else:
                states, weights = layer(states, output_attentions)
            if output_attentions:
                attentions.append(weights)
        if output_hidden_states:
            history.append(states)
        return InternVLVisionOutput(self.layernorm(states), tuple(history), tuple(attentions))


def pixel_shuffle(vision_features: Tensor, scale_factor: float = 0.5) -> Tensor:
    """InternVL v2 space-to-depth in NHWC order, with channels varying fastest."""
    stride = merge_stride(scale_factor)
    if vision_features.ndim != 4 or any(d % stride for d in vision_features.shape[1:3]):
        raise ValueError("Both spatial dimensions must divide evenly into merge blocks")
    batch, height, width, channels = vision_features.shape
    cells = vision_features.reshape(batch, height // stride, stride, width // stride, stride, channels)
    # Output order is (tile, row, column, dy, dx, channel).
    return cells.permute(0, 1, 3, 2, 4, 5).flatten(3)


class InternVLMultiModalProjector(nn.Module):
    """Normalize a merged neighborhood and map it into the text embedding space."""

    def __init__(self, config):
        super().__init__()
        merged = config.vision_config.hidden_size * merge_stride(config.downsample_ratio) ** 2
        width = config.text_config.hidden_size
        self.layer_norm = nn.LayerNorm(merged)
        self.linear_1 = nn.Linear(merged, width)
        self.act = _activation(config.projector_hidden_act)
        self.linear_2 = nn.Linear(width, width)
        for linear in (self.linear_1, self.linear_2):
            nn.init.normal_(linear.weight, std=config.text_config.initializer_range)
            nn.init.zeros_(linear.bias)

    def forward(self, states):
        return self.linear_2(self.act(self.linear_1(self.layer_norm(states))))
