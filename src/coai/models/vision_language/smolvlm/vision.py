"""SmolVLM patch attention and the shared blockwise pixel shuffle.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_attn_mask_utils.py
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..idefics3.vision import (
    Idefics3Connector as SmolVLMConnector,
    Idefics3VisionOutput as SmolVLMVisionOutput,
    Idefics3VisionTransformer,
)


def _additive_layer(layer, states, bias, output_attentions):
    """Keep the score gradient even when every key has the same finite bias."""
    attn = layer.self_attn
    hidden = layer.layer_norm1(states)

    def project(projection):
        return projection(hidden).unflatten(-1, (attn.heads, attn.head_dim)).transpose(1, 2)

    q, k, v = project(attn.q_proj), project(attn.k_proj), project(attn.v_proj)
    scores = (q @ k.transpose(-1, -2)) * attn.head_dim ** -0.5 + bias
    weights = F.dropout(scores.softmax(-1, dtype=torch.float32).to(q.dtype), attn.dropout, attn.training)
    states = states + attn.out_proj((weights @ v).transpose(1, 2).flatten(2))
    return states + layer.mlp(layer.layer_norm2(states)), weights if output_attentions else None


class SmolVLMVisionTransformer(Idefics3VisionTransformer):
    """Use finite additive masking when a view has no visible patch at all."""

    def forward(self, pixel_values, patch_attention_mask=None, *, output_hidden_states=False, output_attentions=False):
        mask = patch_attention_mask
        if mask is None or mask.ndim != 3 or mask.flatten(1).any(1).all():
            return super().forward(
                pixel_values, mask, output_hidden_states=output_hidden_states, output_attentions=output_attentions,
            )

        patch = self.config.patch_size
        if (pixel_values.ndim != 4 or pixel_values.size(1) != self.config.num_channels
                or not pixel_values.is_floating_point() or mask.dtype != torch.bool or not mask.numel()
                or mask.device != pixel_values.device or mask.shape != (
                    len(pixel_values), pixel_values.size(2) // patch, pixel_values.size(3) // patch,
                )):
            raise ValueError("Expected normalized images and a matching boolean patch mask")

        # The position table assigns index zero to every masked patch. The
        # top-left patch also maps to zero, so give only the position bucketer
        # a 1x1 rectangle for empty views. Attention sees the original mask.
        positions = mask.clone()
        positions[:, 0, 0] |= ~mask.flatten(1).any(1)
        pixels = pixel_values.to(self.embeddings.patch_embedding.weight.dtype)
        states = self.embeddings(pixels, positions)
        bias = (~mask.flatten(1)[:, None, None, :]).to(states.dtype) * torch.finfo(states.dtype).min
        if self.encoder.layers[0].self_attn.backend == "sdpa" and not output_attentions:
            states, history, weights = self.encoder(states, bias, output_hidden_states, False)
        else:
            history, weights = [], []
            for layer in self.encoder.layers:
                if output_hidden_states:
                    history.append(states)
                if self.encoder.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    states, probs = checkpoint(
                        _additive_layer, layer, states, bias, output_attentions, use_reentrant=False,
                    )
                else:
                    states, probs = _additive_layer(layer, states, bias, output_attentions)
                if output_attentions:
                    weights.append(probs)
            if output_hidden_states:
                history.append(states)
        return SmolVLMVisionOutput(self.post_layernorm(states), tuple(history), tuple(weights))
