"""Native Llama 4 tile encoder, spatial adapter and language projection.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/configuration_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/raw/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json
https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/raw/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json
"""

from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class Llama4VisionConfig(PretrainedConfig):
    """Square-tile ViT geometry with a shared MLP and merged-patch input width."""

    model_type = "llama4_vision_model"
    image_size: int = 16
    patch_size: int = 4
    num_channels: int = 3
    hidden_size: int = 32
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    intermediate_size: int | None = None
    vision_output_dim: int = 32
    pixel_shuffle_ratio: float = 0.5
    projector_input_dim: int | None = None
    projector_output_dim: int | None = None
    projector_dropout: float = 0.0
    attention_dropout: float = 0.0
    rope_theta: float = 10000.0
    initializer_range: float = 0.02
    norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    vision_feature_layer: int = -1
    vision_feature_select_strategy: str = "default"
    multi_modal_projector_bias: bool = False

    def __post_init__(self):
        sizes = (self.image_size, self.patch_size, self.num_channels, self.hidden_size,
                 self.num_hidden_layers, self.num_attention_heads, self.vision_output_dim)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Vision dimensions must be positive integers")
        if self.hidden_size % (4 * self.num_attention_heads):
            raise ValueError("Each attention head needs a multiple of four channels for 2D RoPE")
        ratio = self.pixel_shuffle_ratio
        if type(ratio) not in (float, int) or not 0 < ratio <= 1 or not (1 / ratio).is_integer():
            raise ValueError("pixel_shuffle_ratio must be the reciprocal of a positive integer")
        if self.image_size % (self.patch_size * self.merge_stride):
            raise ValueError("A tile must contain complete groups of patches on both axes")

        # The adapter sees one concatenated vector per spatial group. Its two
        # bias-free linear layers meet at the same width as the final features.
        widths = dict(intermediate_size=self.hidden_size * self.merge_stride ** 2,
                      projector_input_dim=self.vision_output_dim, projector_output_dim=self.vision_output_dim)
        for name, width in widths.items():
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, width)
            elif type(value) is not int or value != width:
                raise ValueError(f"{name} must equal {width} for this vision adapter")
        if any(not 0 <= p <= 1 for p in (self.attention_dropout, self.projector_dropout)):
            raise ValueError("Dropout probabilities must be in [0, 1]")
        if not all(0 < x < math.inf for x in (self.rope_theta, self.initializer_range, self.norm_eps)):
            raise ValueError("Expected positive finite vision scales")
        if self.hidden_act != "gelu" or self.multi_modal_projector_bias:
            raise ValueError("Llama 4 requires GELU and a bias-free multimodal projector")
        if self.vision_feature_layer != -1 or self.vision_feature_select_strategy != "default":
            raise ValueError("Llama 4 selects the final encoder layer and removes the class token")

    @property
    def merge_stride(self) -> int:
        return int(1 / self.pixel_shuffle_ratio)

    @property
    def tokens_per_tile(self) -> int:
        """Count patch slots after spatial merging, excluding the class token."""
        return (self.image_size // self.patch_size // self.merge_stride) ** 2

    @classmethod
    def from_dict(cls, values):
        """Accept a vision subconfig, including serialized Transformers metadata."""
        keys = {field.name for field in fields(cls)} | {"model_type"}
        return super().from_dict({k: v for k, v in values.items() if k in keys})

    @classmethod
    def released(cls):
        """Return the common Scout and Maverick Instruct vision geometry."""
        return cls(image_size=336, patch_size=14, hidden_size=1408, intermediate_size=5632,
                   num_hidden_layers=34, num_attention_heads=16, vision_output_dim=4096)


class _PatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.size = config.patch_size
        self.linear = nn.Linear(config.num_channels * self.size ** 2, config.hidden_size, bias=False)

    def forward(self, pixels):
        patches = F.unfold(pixels, self.size, stride=self.size)
        return self.linear(patches.transpose(1, 2))


def _tile_rotations(config, device):
    """Use one-based column then row phases and an unrotated trailing class token."""
    side = config.image_size // config.patch_size
    pairs = config.hidden_size // config.num_attention_heads // 4
    indices = torch.arange(side ** 2, device=device)
    xy = torch.stack((indices % side, indices // side), dim=-1) + 1
    powers = torch.arange(pairs, dtype=torch.float32, device=device) / pairs
    inverse = 1.0 / (config.rope_theta ** powers)
    angles = (xy.unsqueeze(-1) * inverse).flatten(1)
    angles = F.pad(angles, (0, 0, 0, 1))
    return torch.complex(angles.cos(), angles.sin())[:, None, :]


class _TileAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_attention_heads
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.o_proj = nn.Linear(width, width)

    def forward(self, x, rotations):
        shape = (*x.shape[:2], self.heads, -1)

        def rotate(states):
            split = states.view(shape)
            pairs = torch.view_as_complex(split.float().unflatten(-1, (-1, 2)))
            rotated = torch.view_as_real(pairs * rotations).flatten(-2)
            return rotated.to(states.dtype).transpose(1, 2)

        q, k = rotate(self.q_proj(x)), rotate(self.k_proj(x))
        v = self.v_proj(x).view(shape).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(context.transpose(1, 2).reshape_as(x))


class _MLP(nn.Module):
    def __init__(self, config, *, adapter=False):
        super().__init__()
        self.adapter = adapter
        self.dropout = config.projector_dropout
        if adapter:
            self.fc1 = nn.Linear(config.intermediate_size, config.projector_input_dim, bias=False)
            self.fc2 = nn.Linear(config.projector_output_dim, config.projector_output_dim, bias=False)
        else:
            self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
            self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        hidden = F.gelu(self.fc1(x))
        if self.adapter:
            hidden = F.dropout(hidden, self.dropout, self.training)
            return F.gelu(self.fc2(hidden))
        return self.fc2(hidden)


class _EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = _TileAttention(config)
        self.mlp = _MLP(config)
        # The 4.57.3 vision tower uses PyTorch's default LayerNorm epsilon.
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, x, rotations):
        x = x + self.self_attn(self.input_layernorm(x), rotations)
        return x + self.mlp(self.post_attention_layernorm(x))


class _Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(_EncoderLayer(config) for _ in range(config.num_hidden_layers))

    def forward(self, x, rotations):
        for layer in self.layers:
            x = layer(x, rotations)
        return x


class _VisionAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stride = config.merge_stride
        self.side = config.image_size // config.patch_size // self.stride
        self.mlp = _MLP(config, adapter=True)

    def forward(self, patches):
        # Move the two intra-block axes next to the channels, in row-major order.
        n, _, width = patches.shape
        grid = patches.reshape(n, self.side, self.stride, self.side, self.stride, width)
        groups = grid.transpose(2, 3).reshape(n, self.side ** 2, -1)
        return self.mlp(groups)


class Llama4VisionModel(nn.Module):
    """Encode independent tiles into [tiles, tokens_per_tile, vision_output_dim]."""

    def __init__(self, config: Llama4VisionConfig):
        super().__init__()
        self.config = config
        width = config.hidden_size
        length = (config.image_size // config.patch_size) ** 2 + 1
        self.patch_embedding = _PatchEmbedding(config)
        self.class_embedding = nn.Parameter(torch.randn(width) * width ** -0.5)
        self.positional_embedding_vlm = nn.Parameter(torch.randn(length, width) * width ** -0.5)
        self.layernorm_pre = nn.LayerNorm(width)
        self.layernorm_post = nn.LayerNorm(width)
        self.model = _Encoder(config)
        self.vision_adapter = _VisionAdapter(config)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=config.initializer_range)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, pixel_values: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Attend to every patch within each tile. The reference ignores attention_mask."""
        cfg = self.config
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (cfg.num_channels, cfg.image_size, cfg.image_size):
            raise ValueError("Expected [tiles, channels, image_size, image_size] pixel_values")
        patches = self.patch_embedding(pixel_values.to(self.patch_embedding.linear.weight.dtype))
        cls = self.class_embedding.expand(patches.size(0), 1, -1)
        x = self.layernorm_pre(torch.cat((patches, cls), dim=1) + self.positional_embedding_vlm)
        x = self.model(x, _tile_rotations(cfg, x.device))
        return self.vision_adapter(self.layernorm_post(x)[:, :-1])


class Llama4MultiModalProjector(nn.Module):
    """Map vision features to the decoder width of the full multimodal config."""

    def __init__(self, config):
        super().__init__()
        self.linear_1 = nn.Linear(config.vision_config.vision_output_dim, config.text_config.hidden_size, bias=False)

    def forward(self, image_features: Tensor) -> Tensor:
        return self.linear_1(image_features)
