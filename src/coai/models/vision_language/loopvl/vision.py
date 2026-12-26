"""Penguin vision tower and LoopVL visual conditioning layers.

https://github.com/Tier-Flow/LoopVL/tree/main/runtime/penguin_encoder
https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin/vision
https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin/recurrent
"""

import torch
from torch import nn
from torch.nn import functional as F

from ...language.hrm_text.modeling_hrm_text import normalize, rotary_phases
from ...language.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm


class PenguinBlock(Qwen3DecoderLayer):
    """Qwen3 projections with noncausal attention inside exactly one image."""

    def forward(self, x, phases):
        attn = self.self_attn
        q, k, v = attn.project(self.input_layernorm(x), phases)
        if attn.groups > 1:
            k = k.repeat_interleave(attn.groups, 1)
            v = v.repeat_interleave(attn.groups, 1)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + attn.o_proj(mixed.transpose(1, 2).flatten(2))
        return x + self.mlp(self.post_attention_layernorm(x))


class PenguinEncoder(nn.Module):
    """Bidirectional transformer with independent height and width rotary axes."""

    def __init__(self, config):
        super().__init__()
        geometry = config.geometry()
        self.config = config
        self.layers = nn.ModuleList(PenguinBlock(geometry, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, patches, h, w, merge):
        # The processor enumerates local merge blocks before moving to the
        # next block. Permute the original raster positions in the same way.
        order = torch.arange(h*w, device=patches.device).view(h//merge, merge, w//merge, merge)
        order = order.transpose(1, 2).reshape(-1)
        positions = torch.stack((order // w, order % w))[:, None]
        x = patches[None]
        phases = rotary_phases(positions, self.config.head_dim, self.config.rope_theta, x.dtype)
        for layer in self.layers:
            x = layer(x, phases)
        x = self.norm(x).reshape(h//merge, w//merge, merge, merge, -1)
        raster = x.permute(0, 2, 1, 3, 4).reshape(1, h, w, -1)
        if merge > 1:
            reduced = F.interpolate(raster.permute(0, 3, 1, 2), (h//merge, w//merge),
                                    mode="bilinear", align_corners=False)
            raster = reduced.permute(0, 2, 3, 1)
        return raster.flatten(0, 2)


class PenguinVisionEncoder(nn.Module):
    """Pack patch embeddings once and isolate each grid in attention."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        # Preserve the nesting of the published flat SafeTensors archive.
        self.model = nn.Module()
        self.model.embeddings = nn.Module()
        self.model.embeddings.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, config.patch_size, stride=config.patch_size,
        )
        self.model.encoder = PenguinEncoder(config)

    def forward(self, pixels, grids):
        cfg = self.config
        if not grids or any(
            len(g) != 3 or any(type(n) is not int or n < 1 for n in g)
            or g[0] % g[2] or g[1] % g[2] for g in grids
        ):
            raise ValueError("Expected positive, divisible image grids")
        sizes = [h*w for h, w, _ in grids]
        conv = self.model.embeddings.patch_embedding
        if (pixels.shape != (sum(sizes), cfg.num_channels * cfg.patch_size ** 2)
                or not pixels.is_floating_point() or pixels.device != conv.weight.device):
            raise ValueError("Patch tensor does not match the encoder device or declared grids")
        tiles = pixels.to(conv.weight.dtype).view(-1, cfg.num_channels, cfg.patch_size, cfg.patch_size)
        embeddings = conv(tiles).flatten(1)
        return torch.cat([
            self.model.encoder(block, h, w, merge)
            for block, (h, w, merge) in zip(embeddings.split(sizes), grids, strict=True)
        ])


class VisionProjector(nn.Module):
    """Project frozen visual features back to the unscaled token embedding basis."""

    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.fc1 = nn.Linear(config.vision_config.hidden_size, width)
        self.fc2 = nn.Linear(width, width)
        self.register_buffer("visual_embedding_scale", torch.tensor(1.0))

    def forward(self, features):
        hidden = F.gelu(self.fc1(features.to(self.fc1.weight.dtype)))
        return normalize(self.fc2(hidden), 1e-6) * self.visual_embedding_scale


class VisualGate(nn.Module):
    """Combine the instruction mean and each visual high-state independently."""

    def __init__(self, width, gate_dim):
        super().__init__()
        self.visual_proj = nn.Linear(width, gate_dim, bias=False)
        self.query_proj = nn.Linear(width, gate_dim, bias=False)
        self.out_proj = nn.Linear(gate_dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, states, instruction):
        weights = instruction.to(states.dtype).unsqueeze(-1)
        mean = (weights * states).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp_min(1.)
        dtype = self.visual_proj.weight.dtype
        with torch.autocast(device_type=states.device.type, enabled=False):
            joint = self.visual_proj(states.to(dtype)) + self.query_proj(mean.to(dtype))
            score = self.out_proj(F.silu(joint))
            # Preserve the unrestricted forward value but bound the sigmoid
            # argument for its surrogate derivative, as in the released gate.
            bounded = score + (score.clamp(-8, 8) - score).detach()
            proxy = 2. * bounded.sigmoid()
            gate = 2. * score.detach().sigmoid() + proxy - proxy.detach()
        return gate.to(states.dtype)


class VisualAnchor(nn.Module):
    """Inject the original scaled visual input at each model-loop boundary."""

    def __init__(self, config):
        super().__init__()
        self.raw_alpha = nn.Parameter(torch.full((config.text_config.H_cycles,), float(config.anchor_raw_init)))
        self.max_scale = config.anchor_max_scale

    def forward(self, original, gates, cycle):
        strength = self.max_scale * self.raw_alpha[cycle].sigmoid()
        return strength.to(original.dtype) * gates * original
