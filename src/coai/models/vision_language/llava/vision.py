"""LLaVA's fixed-grid CLIP tower and two-layer multimodal projector.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clip/modeling_clip.py
https://github.com/haotian-liu/LLaVA/blob/main/llava/model/multimodal_encoder/clip_encoder.py
https://github.com/haotian-liu/LLaVA/blob/main/llava/model/multimodal_projector/builder.py
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .configuration_llava import LlavaConfig, LlavaVisionConfig


class SpatialPatchProjection(nn.Conv2d):
    """Apply one shared matrix to non-overlapping windows with Conv2d weights.

    https://docs.pytorch.org/docs/stable/generated/torch.nn.Unfold.html
    https://docs.pytorch.org/docs/stable/notes/cuda.html

    A projection-cache miss can shrink a batch from a full clip to one
    frame. cuDNN may select different FP32 or TF32 convolution kernels at
    those sizes, even when the caller requested full-precision matmul.
    For CUDA FP32, use the same matmul precision policy as the transformer.
    Keep the original parameter layout, module hooks, gradients and state
    dict. No process-wide backend flag is modified.
    """

    def __init__(self, in_channels, out_channels, size, *, bias=True):
        super().__init__(in_channels, out_channels, size, stride=size, bias=bias)

    def _project_cells(self, pixels: Tensor) -> Tensor:
        """Map [N, C, H, W] to [N, D, floor(H / K), floor(W / K)]."""
        h, w = self.kernel_size
        # The kernel and stride coincide. Flattening the channel and two
        # patch axes materializes at most one copy of each input element.
        windows = pixels.unfold(2, h, h).unfold(3, w, w)
        cells = windows.permute(0, 2, 3, 1, 4, 5).flatten(3)
        projected = F.linear(cells, self.weight.flatten(1), self.bias)
        return projected.permute(0, 3, 1, 2)

    def forward(self, pixels: Tensor) -> Tensor:
        if pixels.is_cuda and pixels.dtype == torch.float32 and not torch.is_autocast_enabled():
            return self._project_cells(pixels)
        return super().forward(pixels)


class _Embeddings(nn.Module):
    def __init__(self, config: LlavaVisionConfig):
        super().__init__()
        width, patch = config.hidden_size, config.patch_size
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.patch_embedding = SpatialPatchProjection(config.num_channels, width, patch, bias=False)
        self.position_embedding = nn.Embedding(1 + (config.image_size // patch) ** 2, width)
        nn.init.normal_(self.class_embedding, std=width ** -0.5 * config.initializer_factor)
        for layer in (self.patch_embedding, self.position_embedding):
            nn.init.normal_(layer.weight, std=config.initializer_range * config.initializer_factor)

    def forward(self, pixels):
        patches = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        patches = patches.flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(patches.size(0), 1, -1)
        return torch.cat((cls, patches), dim=1) + self.position_embedding.weight[None]


class _Attention(nn.Module):
    """Bidirectional self-attention over the class token and all patch tokens."""

    def __init__(self, config, backend):
        super().__init__()
        self.heads = config.num_attention_heads
        self.backend = backend
        self.dropout = config.attention_dropout
        d = config.hidden_size
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.q_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):
        def split(proj):
            return proj(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
        dropout = self.dropout if self.training else 0.
        if self.backend == "sdpa":
            mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            score = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
            weights = score.float().softmax(-1).to(q.dtype)
            mixed = F.dropout(weights, dropout, self.training) @ v
        return self.out_proj(mixed.transpose(1, 2).flatten(2))


class _MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.quick = config.hidden_act == "quick_gelu"

    def forward(self, x):
        hidden = self.fc1(x)
        return self.fc2(hidden * torch.sigmoid(1.702 * hidden) if self.quick else F.gelu(hidden))


class _Block(nn.Module):
    def __init__(self, config, backend):
        super().__init__()
        self.self_attn = _Attention(config, backend)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = _MLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        scale = config.hidden_size ** -0.5 * config.initializer_factor
        for layer in (self.self_attn.k_proj, self.self_attn.v_proj, self.self_attn.q_proj,
                      self.self_attn.out_proj, self.mlp.fc1, self.mlp.fc2):
            std = scale * (2 * config.num_hidden_layers) ** -0.5
            if layer is self.self_attn.out_proj:
                std = scale
            elif layer is self.mlp.fc1:
                std = scale * 2 ** -0.5
            nn.init.normal_(layer.weight, std=std)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _VisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        v = config.vision_config
        self.embeddings = _Embeddings(v)
        # The spelling of pre_layrnorm is part of the upstream state dict.
        self.pre_layrnorm = nn.LayerNorm(v.hidden_size, eps=v.layer_norm_eps)
        self.encoder = nn.Module()
        # CLIP uses bidirectional attention. The native CUDA decoder
        # kernel is causal, so the vision tower uses PyTorch SDPA.
        backend = "sdpa" if config.attention_backend == "cuda" else config.attention_backend
        self.encoder.layers = nn.ModuleList(_Block(v, backend) for _ in range(v.num_hidden_layers))
        # CLIP applies this norm only to its pooled output. LLaVA reads earlier states.
        self.post_layernorm = nn.LayerNorm(v.hidden_size, eps=v.layer_norm_eps)
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(self, pixels, indices):
        hidden = self.pre_layrnorm(self.embeddings(pixels))
        selected = {0: hidden} if 0 in indices else {}
        last = max(indices)
        for i, layer in enumerate(self.encoder.layers, 1):
            if i > last:
                break
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                hidden = checkpoint(layer, hidden, use_reentrant=False)
            else:
                hidden = layer(hidden)
            if i in indices:
                selected[i] = hidden
        return tuple(selected[i] for i in indices)


class LlavaVisionTower(nn.Module):
    """Retain just the requested CLIP hidden states in feature order."""

    def __init__(self, config: LlavaConfig):
        super().__init__()
        self.vision_model = _VisionTransformer(config)
        depth = config.vision_config.num_hidden_layers + 1
        self.indices = tuple(i % depth for i in config.feature_indices)
        self.include_cls = config.vision_feature_select_strategy == "full"

    def forward(self, pixel_values: Tensor) -> Tensor:
        states = self.vision_model(pixel_values, self.indices)
        if not self.include_cls:
            states = tuple(x[:, 1:] for x in states)
        return states[0] if len(states) == 1 else torch.cat(states, dim=-1)


class LlavaMultiModalProjector(nn.Module):
    """Map the concatenated CLIP channels into the Llama residual stream."""

    def __init__(self, config):
        super().__init__()
        width = config.vision_config.hidden_size * len(config.feature_indices)
        dim, bias = config.text_config.hidden_size, config.multimodal_projector_bias
        self.linear_1 = nn.Linear(width, dim, bias=bias)
        self.act = {"gelu": nn.GELU, "silu": nn.SiLU, "relu": nn.ReLU}[config.projector_hidden_act]()
        self.linear_2 = nn.Linear(dim, dim, bias=bias)
        for layer in (self.linear_1, self.linear_2):
            nn.init.normal_(layer.weight, std=config.text_config.initializer_range)
            if bias:
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.linear_2(self.act(self.linear_1(features)))
