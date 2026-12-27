"""Variable-resolution Pixtral encoding and Mistral Small 3.1 patch projection.

https://arxiv.org/abs/2410.07073
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....nn.activations import activation_fn
from ....nn.patches import SpatialPatchProjection
from ...language.mistral.modeling_mistral import MistralRMSNorm, MistralRotaryEmbedding
from .configuration_mistral3 import Mistral3Config, PixtralVisionConfig
from .processing_mistral3 import image_sizes_for


class PixtralVisionOutput(NamedTuple):
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


def _phases(config, grids, states):
    """Restart both axes per image. Even frequency indices encode rows, odd encode columns."""
    dim = config.head_dim
    freq = 1. / config.rope_theta ** (torch.arange(0, dim, 2, device=states.device).float() / dim)
    angles = []
    for h, w in grids:
        rows = torch.arange(h, device=states.device).repeat_interleave(w)
        cols = torch.arange(w, device=states.device).repeat(h)
        angles.append(torch.cat((torch.outer(rows, freq[::2]), torch.outer(cols, freq[1::2])), -1))
    # Transformers stores Q and K in half-split rotary order.
    phase = torch.cat(angles).repeat(1, 2)
    return phase.cos().to(states.dtype), phase.sin().to(states.dtype)


class _PixtralAttention(nn.Module):
    """Project all real patches together and normalize attention within each image."""

    def __init__(self, config, backend):
        super().__init__()
        width = config.hidden_size
        self.head_dim = config.head_dim
        self.backend = backend
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, states, phases, lengths, output_attentions):
        def heads(layer):
            return layer(states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = MistralRotaryEmbedding.apply_rotation(heads(self.q_proj), phases)
        k = MistralRotaryEmbedding.apply_rotation(heads(self.k_proj), phases)
        v = heads(self.v_proj)
        dropout = self.dropout if self.training else 0.
        # Avoid allocating a quadratic cross-image mask in normal execution.
        weights = q.new_zeros(*q.shape[:3], q.size(2)) if output_attentions else None
        contexts, start = [], 0
        for length in lengths:
            end = start + length
            qi, ki, vi = (x[:, :, start:end] for x in (q, k, v))
            if self.backend == "sdpa" and not output_attentions:
                contexts.append(F.scaled_dot_product_attention(qi, ki, vi, dropout_p=dropout))
            else:
                scores = (qi @ ki.transpose(-1, -2)) * self.head_dim ** -0.5
                probs = F.dropout(scores.float().softmax(-1).to(q.dtype), p=dropout)
                contexts.append(probs @ vi)
                if weights is not None:
                    weights[:, :, start:end, start:end] = probs
            start = end
        mixed = torch.cat(contexts, dim=2).transpose(1, 2).flatten(2)
        return self.o_proj(mixed), weights


class _PixtralMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, width = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(dim, width, bias=False)
        self.up_proj = nn.Linear(dim, width, bias=False)
        self.down_proj = nn.Linear(width, dim, bias=False)
        self.act = activation_fn(config.hidden_act)

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class _PixtralLayer(nn.Module):
    def __init__(self, config, backend):
        super().__init__()
        self.attention_norm = MistralRMSNorm(config.hidden_size, 1e-5)
        self.attention = _PixtralAttention(config, backend)
        self.ffn_norm = MistralRMSNorm(config.hidden_size, 1e-5)
        self.feed_forward = _PixtralMLP(config)

    def forward(self, states, phases, lengths, output_attentions):
        update, weights = self.attention(self.attention_norm(states), phases, lengths, output_attentions)
        states = states + update
        return states + self.feed_forward(self.ffn_norm(states)), weights


def _initialize(module, std):
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(layer.weight, std=std)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


class PixtralVisionModel(nn.Module):
    """Return a packed [1, sum(patches), width] sequence with no CLS or padding."""

    def __init__(self, config: PixtralVisionConfig, *, attention_backend="sdpa", gradient_checkpointing=False):
        super().__init__()
        self.config = config
        self.patch_size = p = config.patch_size
        self.gradient_checkpointing = gradient_checkpointing
        # A mixed-resolution canvas and a standalone image can trigger
        # different cuDNN TF32 policies. Keep the exact checkpoint layout
        # while using the decoder's matmul policy for CUDA FP32 patches.
        self.patch_conv = SpatialPatchProjection(config.num_channels, config.hidden_size, p, bias=False)
        self.ln_pre = MistralRMSNorm(config.hidden_size, 1e-5)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            _PixtralLayer(config, attention_backend) for _ in range(config.num_hidden_layers)
        )
        _initialize(self, config.initializer_range)

    def forward(self, pixel_values, image_sizes=None, *, output_hidden_states=False, output_attentions=False):
        if image_sizes is None:
            image_sizes = [pixel_values.shape[-2:]] * len(pixel_values)
        weight = self.patch_conv.weight
        sizes = image_sizes_for(self.config, image_sizes, pixel_values, device=weight.device)
        grids = [(h // self.patch_size, w // self.patch_size) for h, w in sizes]
        patches = self.patch_conv(pixel_values.to(weight.dtype))
        images = [x[:, :h, :w].flatten(1).T for x, (h, w) in zip(patches, grids)]
        states = self.ln_pre(torch.cat(images)[None])
        phases = _phases(self.config, grids, states)
        lengths = [h * w for h, w in grids]
        history, attention = [], []
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.transformer.layers:
            if output_hidden_states:
                history.append(states)
            if recompute:
                states, probs = checkpoint(layer, states, phases, lengths, output_attentions, use_reentrant=False)
            else:
                states, probs = layer(states, phases, lengths, output_attentions)
            if output_attentions:
                attention.append(probs)
        if output_hidden_states:
            history.append(states)
        return PixtralVisionOutput(states, tuple(history), tuple(attention))


class Mistral3PatchMerger(nn.Module):
    """Flatten each nonoverlapping spatial window in channel, row, column order."""

    def __init__(self, config: Mistral3Config):
        super().__init__()
        self.patch_size = config.vision_config.patch_size
        self.spatial_merge_size = config.spatial_merge_size
        dim = config.vision_config.hidden_size
        self.merging_layer = nn.Linear(dim * self.spatial_merge_size ** 2, dim, bias=False)

    def forward(self, image_features, image_sizes):
        p, m = self.patch_size, self.spatial_merge_size
        grids = [(int(h) // p, int(w) // p) for h, w in image_sizes]
        images = image_features.split([h * w for h, w in grids])
        windows = []
        for features, (h, w) in zip(images, grids):
            # Unfold drops incomplete edge windows after all real patches attended.
            grid = features.T.reshape(1, -1, h, w)
            windows.append(F.unfold(grid, kernel_size=m, stride=m)[0].T)
        return self.merging_layer(torch.cat(windows))


class Mistral3MultiModalProjector(nn.Module):
    """Normalize before merging, then project each merged cell to the decoder width."""

    def __init__(self, config: Mistral3Config):
        super().__init__()
        vision, text = config.vision_config, config.text_config
        bias = config.multimodal_projector_bias
        self.norm = MistralRMSNorm(vision.hidden_size, text.rms_norm_eps)
        self.patch_merger = Mistral3PatchMerger(config)
        self.linear_1 = nn.Linear(vision.hidden_size, text.hidden_size, bias=bias)
        self.act = activation_fn(config.projector_hidden_act)
        self.linear_2 = nn.Linear(text.hidden_size, text.hidden_size, bias=bias)
        _initialize(self, text.initializer_range)

    def forward(self, image_features, image_sizes):
        merged = self.patch_merger(self.norm(image_features), image_sizes)
        return self.linear_2(self.act(self.linear_1(merged)))
