"""Dense Qwen3.5 multi-token prediction over already aligned inputs.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/model.safetensors.index.json
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_5_mtp.py
"""

from dataclasses import replace

import torch
from torch import Tensor, nn

from ...language.qwen3_5 import Qwen3_5TextConfig
from ...language.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm


class Qwen3_5MTP(nn.Module):
    """One draft step with the parent model's embedding and vocabulary projection."""

    def __init__(self, text_config: Qwen3_5TextConfig, num_hidden_layers: int):
        super().__init__()
        if type(num_hidden_layers) is not int or num_hidden_layers < 1:
            raise ValueError("An enabled MTP head needs a positive integer number of layers")
        config = replace(
            text_config, num_hidden_layers=num_hidden_layers,
            layer_types=("full_attention",) * num_hidden_layers,
        )
        self.rotary_width = config.rotary_width
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.dim, config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.dim, config.rms_norm_eps)
        self.fc = nn.Linear(2 * config.dim, config.dim, bias=False)
        self.layers = nn.ModuleList(Qwen3_5DecoderLayer(config, i) for i in range(num_hidden_layers))
        self.norm = Qwen3_5RMSNorm(config.dim, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        next_embeddings: Tensor,
        phases: tuple[Tensor, Tensor],
        *,
        attention_mask: Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> Tensor:
        """Pair final normalized states and phases at t with embeddings at t+1.

        The shared LM head maps the normalized result to logits for t+2.
        Each call supplies its own full causal context and keeps both gradients.
        """
        if (hidden_states.ndim != 3 or hidden_states.size(-1) != self.fc.out_features
                or next_embeddings.shape != hidden_states.shape):
            raise ValueError("hidden_states and next_embeddings must both have shape [B, T, hidden_size]")
        batch, length, _ = hidden_states.shape
        if (not isinstance(phases, tuple) or len(phases) != 2
                or any(x.shape != (batch, 1, length, self.rotary_width) for x in phases)):
            raise ValueError("phases must be a (cos, sin) pair of shape [B, 1, T, rotary_width]")
        if attention_mask is not None and (
            attention_mask.shape != (batch, length) or attention_mask.dtype != torch.bool
        ):
            raise ValueError("attention_mask must be a boolean tensor of shape [B, T]")
        if type(spec_step_idx) is not int or spec_step_idx < 0:
            raise ValueError("spec_step_idx must be a nonnegative integer")

        embedding = self.pre_fc_norm_embedding(next_embeddings)
        hidden = self.pre_fc_norm_hidden(hidden_states)
        states = self.fc(torch.cat((embedding, hidden), dim=-1))
        layer = self.layers[spec_step_idx % len(self.layers)]
        states, _, _, _ = layer(
            states, phases, offset=0, prefix=None, attention_mask=attention_mask,
            use_cache=False, output_attentions=False,
        )
        return self.norm(states)
