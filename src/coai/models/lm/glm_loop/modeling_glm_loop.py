"""GLM-5.4 text research model with request-local, per-visit KV snapshots.

https://huggingface.co/zai-org/GLM-5.4
https://docs.z.ai/guides/llm/glm-5.4
https://raw.githubusercontent.com/sgl-project/sglang/refs/pull/60922/head/python/sglang/srt/models/glm_loop.py
https://raw.githubusercontent.com/vllm-project/vllm/refs/pull/77220/head/vllm/models/glm_loop/common/layout.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....nn.rotary_decoder import RotaryDecoderModel, RotaryForCausalLM, decoder_mask, next_token_loss
from ..deepseek_v3 import DeepseekV3MLP, DeepseekV3MoE, DeepseekV3RMSNorm
from .attention_glm_loop import GlmLoopAttention, local_window
from .configuration_glm_loop import GlmLoopConfig


class GlmLoopModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]
    loop_gates: tuple[Tensor, ...]
    index_routes: tuple[Tensor, ...]


class GlmLoopCausalLMOutput(NamedTuple):
    logits: Tensor
    loss: Tensor | None
    aux_loss: Tensor | None
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]
    loop_gates: tuple[Tensor, ...]
    index_routes: tuple[Tensor, ...]


class _Layer(nn.Module):
    """One physical pre-norm block, including all shared and routed experts."""

    def __init__(self, config: GlmLoopConfig, index: int):
        super().__init__()
        self.input_layernorm = DeepseekV3RMSNorm(config.dim, config.rms_norm_eps)
        self.self_attn = GlmLoopAttention(config, index)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.dim, config.rms_norm_eps)
        self.mlp = DeepseekV3MLP(config) if config.mlp_layer_types[index] == "dense" else DeepseekV3MoE(config)

    def forward(self, states, phases, **options):
        update, snapshot, routes, probs = self.self_attn(self.input_layernorm(states), phases, **options)
        states = states + update
        return states + self.mlp(self.post_attention_layernorm(states)), snapshot, routes, probs


def _gate_input(states: Tensor) -> Tensor:
    # Parameter-free RMSNorm with PyTorch's default epsilon, independent
    # of the learned decoder norms. Older supported PyTorch lacks rms_norm.
    if hasattr(F, "rms_norm"):
        return F.rms_norm(states, (states.size(-1),))
    x = states.float() if states.element_size() < 4 else states
    return (x * (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt()).to(states.dtype)


def _layout(states, offset, cache, attention_mask, position_ids, cache_position):
    """Separate append-only physical slots, visibility and logical RoPE positions."""
    batch, steps, _ = states.shape
    device = states.device
    slots = torch.arange(offset, offset + steps, device=device)
    if cache_position is not None and (
        cache_position.dtype not in (torch.int32, torch.long) or cache_position.device != device
        or not torch.equal(cache_position, slots)
    ):
        raise ValueError("cache_position must enumerate consecutive new physical slots")
    previous = None if cache is None else cache.layers[0].get("mask")
    if cache is not None and (
        previous is None or previous.shape != (batch, offset) or previous.device != device
        or previous.dtype != torch.bool
    ):
        raise ValueError("Invalid cached prefix mask")
    if attention_mask is None:
        active = torch.ones((batch, steps), device=device, dtype=torch.bool)
        if previous is not None:
            active = torch.cat((previous, active), dim=1)
    else:
        if (attention_mask.shape != (batch, offset + steps) or attention_mask.device != device
                or not ((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError("Expected a binary attention mask covering prefix and suffix")
        active = attention_mask.bool()
        if previous is not None and not torch.equal(previous, active[:, :offset]):
            raise ValueError("The attention mask cannot change a cached prefix")
    if position_ids is None:
        position_ids = RotaryForCausalLM.position_ids_from_mask(active)[:, offset:]
    elif (position_ids.shape not in ((1, steps), (batch, steps)) or position_ids.device != device
          or position_ids.dtype not in (torch.int32, torch.long)):
        raise ValueError("Expected one integer position ID per suffix token")
    visible = decoder_mask(steps, offset + steps, device, None, active)[:, 0]
    return active, position_ids, visible


class GlmLoopModel(RotaryDecoderModel):
    """One physical stack and a logical visit schedule for causal text."""

    config_class = GlmLoopConfig
    layer_class = _Layer

    def __init__(self, config: GlmLoopConfig):
        super().__init__(config)
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.dim, 1) for _ in range(config.loop_cycles) if config.loop_cycles > 1
        )
        self.loop_damp_gates.apply(self._initialize)

    def _offset(self, batch: int, cache: DecoderCache | None) -> int:
        if cache is None:
            return 0
        if (not isinstance(cache, DecoderCache) or cache.owner is not self._cache_owner
                or cache.batch_size != batch or cache.length < 1
                or len(cache.layers) != self.config.effective_num_hidden_layers):
            raise ValueError("Incompatible GLM Loop cache owner, batch or visit count")
        return cache.length

    def inspect(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
        cache_position: Tensor | None = None, past_key_values: DecoderCache | None = None,
        use_cache: bool = False, output_hidden_states: bool = False,
        output_attentions: bool = False, output_router_logits: bool = False,
    ) -> GlmLoopModelOutput:
        """Return visit-ordered diagnostics and optionally an independent snapshot.

        With output_attentions, repeated hybrid visits expose global then
        local columns. The same physical token can carry probability in both.
        """
        if output_router_logits:
            raise ValueError("GLM uses noaux_tc routing without auxiliary router logits")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None and (input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long)):
            raise ValueError("Expected integer input_ids of shape [batch, time]")
        states = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
        cfg = self.config
        if states.ndim != 3 or states.size(-1) != cfg.dim or not states.numel() or not states.is_floating_point():
            raise ValueError("Expected nonempty floating states [batch, time, hidden_size]")
        batch, steps, _ = states.shape
        offset = self._offset(batch, past_key_values)
        active, positions, visible = _layout(
            states, offset, past_key_values, attention_mask, position_ids, cache_position,
        )
        phases = self.rotary_emb(positions, states.dtype)
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (use_cache or past_key_values is not None):
            raise ValueError("Gradient checkpointing requires cache-free training")

        start = cfg.loop_prelude_layers
        stop = start + cfg.loop_layers
        window = None
        if cfg.loop_kv_mode == "hybrid" and cfg.loop_cycles > 1:
            window = local_window(visible, active, offset, cfg.loop_swa_window)
        history, attentions, snapshots, gates, indices = [], [], [], [], []
        first_routes, first_banks = {}, {}
        routes = None
        for slot, index in enumerate(cfg.visit_order):
            in_loop = start <= index < stop
            repeated = in_loop and slot != index
            if self.loop_damp_gates and index == start:
                cycle = (slot - start) // cfg.loop_layers
                cycle_input = states
                gates.append(self.loop_damp_gates[cycle](_gate_input(states)).sigmoid())
            if output_hidden_states:
                history.append(states)
            layer = self.layers[index]
            options = dict(
                prefix={} if past_key_values is None else past_key_values.layers[slot],
                visible=visible, routes=first_routes[index] if repeated else routes,
                repeated=repeated, first_bank=first_banks.get(index),
                window=window if repeated else None, output_attentions=output_attentions,
            )
            if recompute:
                result = checkpoint(layer, states, phases, use_reentrant=False, **options)
            else:
                result = layer(states, phases, **options)
            states, snapshot, routes, probs = result
            if in_loop and not repeated:
                first_routes[index] = routes
                if window is not None:
                    first_banks[index] = snapshot["latent"]
            if self.loop_damp_gates and index == stop - 1:
                states = cycle_input + gates[-1] * (states - cycle_input)
            if use_cache:
                snapshots.append(snapshot)
            if output_attentions:
                attentions.append(probs)
                indices.append(routes)

        hidden = self.norm(states)
        if output_hidden_states:
            history.append(hidden)
        cache = None
        if use_cache:
            snapshots[0]["mask"] = active.clone()
            cache = DecoderCache(self._cache_owner, offset + steps, batch, tuple(snapshots))
        return GlmLoopModelOutput(
            hidden, cache, tuple(history), tuple(attentions), (), tuple(gates), tuple(indices),
        )

    def forward(self, input_ids: Tensor | None = None, **options) -> Tensor:
        return self.inspect(input_ids, **options).last_hidden_state

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None, **options):
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, **options)
        return result.last_hidden_state, result.past_key_values


class GlmLoopForCausalLM(RotaryForCausalLM):
    """Native CoAI language head with shared prefill, generation and loss hooks."""

    config_class = GlmLoopConfig
    backbone_class = GlmLoopModel

    def forward(self, input_ids: Tensor | None = None, **options) -> Tensor:
        return self.lm_head(self.model(input_ids, **options))

    def inspect(
        self, input_ids: Tensor | None = None, *, labels: Tensor | None = None,
        logits_to_keep: int = 0, **options,
    ) -> GlmLoopCausalLMOutput:
        """Use unshifted labels and -100 for ignored targets."""
        if type(logits_to_keep) is not int or logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("Expected a nonnegative logits suffix length, zero with labels")
        result = self.model.inspect(input_ids, **options)
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None if labels is None else next_token_loss(logits, labels)
        return GlmLoopCausalLMOutput(
            logits, loss, None, result.past_key_values, result.hidden_states,
            result.attentions, result.router_logits, result.loop_gates, result.index_routes,
        )

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: DecoderCache | None = None, **options):
        hidden, updated = self.decode_hidden(tokens, cache, **options)
        return self.output(hidden), updated
