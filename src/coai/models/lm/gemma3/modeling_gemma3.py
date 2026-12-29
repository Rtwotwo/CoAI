"""Independent PyTorch implementation of the Gemma 3 text decoder.

Google's local and global attention blocks use different rotary coordinates.
Image features enter at the same scale as the text lookup output.

https://arxiv.org/abs/2503.19786
https://github.com/google/gemma_pytorch/blob/main/gemma/gemma3_model.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/modeling_gemma3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py
"""

from dataclasses import replace
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....cache_utils import DecoderCache, LayerCache
from ....generation.multimodal import MultimodalCache
from ....nn.rotary_decoder import (
    CheckpointDecoder, DecoderRotary, GatedMLP, RotaryForCausalLM, decoder_mask, next_token_loss,
)
from .configuration_gemma3 import Gemma3TextConfig


class Gemma3Cache(MultimodalCache):
    """Grouped KV, absolute key validity and a valid-token count per row."""

    def select(self, rows: Tensor) -> "Gemma3Cache":
        """Fork all layers and row metadata together."""
        selected = super().select(rows)
        return Gemma3Cache(selected.kv, selected.key_mask, selected.next_position)


class Gemma3TextScaledWordEmbedding(nn.Embedding):
    """Round the square-root scale to the weight dtype before multiplication."""

    def forward(self, input_ids: Tensor) -> Tensor:
        values = super().forward(input_ids)
        return values * values.new_tensor(self.embedding_dim ** 0.5)


class Gemma3RMSNorm(nn.Module):
    """Apply the unit-offset gain in float32, including for per-head Q and K."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        work = x.float()
        normalized = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * (1. + self.weight.float())).to(x.dtype)


class Gemma3RotaryEmbedding(nn.Module):
    """Rebuild both nonpersistent frequency tables together on checkpoint restore."""

    def __init__(self, config: Gemma3TextConfig):
        super().__init__()
        self.global_rope = DecoderRotary(config)
        self.local_rope = DecoderRotary(replace(config, rope_theta=config.rope_local_base_freq, rope_scaling=None))

    def forward(self, positions: Tensor, dtype: torch.dtype):
        return {
            "sliding_attention": self.local_rope(positions, dtype),
            "full_attention": self.global_rope(positions, dtype),
        }


class Gemma3Attention(nn.Module):
    """Project grouped heads, normalize before rotation and cache unrepeated K/V."""

    def __init__(self, config: Gemma3TextConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        self.scale = config.query_pre_attn_scalar ** -0.5
        self.dropout = config.attention_dropout
        self.backend = config.attention_backend
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.dim, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.dim, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.dim, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.dim, bias=config.attention_bias)
        self.q_norm = Gemma3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Gemma3RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, states, phases, mask, prefix, output_attentions):
        def heads(projection):
            return projection(states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        query = DecoderRotary.apply_rotation(self.q_norm(heads(self.q_proj)), phases)
        key = DecoderRotary.apply_rotation(self.k_norm(heads(self.k_proj)), phases)
        value = heads(self.v_proj)
        if prefix is not None:
            key = prefix.append("key", key, axis=2)
            value = prefix.append("value", value, axis=2)
        snapshot = {"key": key, "value": value}
        if self.groups > 1:
            key = key.repeat_interleave(self.groups, dim=1)
            value = value.repeat_interleave(self.groups, dim=1)
        if self.backend == "sdpa" and not output_attentions:
            mixed = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, scale=self.scale,
                dropout_p=self.dropout if self.training else 0.,
            )
            weights = None
        else:
            # The 4.57.3 Gemma3Attention call does not forward attn_logit_softcapping
            # to its eager kernel. Only the final vocabulary cap is active.
            scores = (query @ key.transpose(-1, -2)) * self.scale
            weights = (scores + mask).softmax(-1, dtype=torch.float32).to(query.dtype)
            weights = F.dropout(weights, self.dropout, self.training)
            mixed = weights @ value
        update = self.o_proj(mixed.transpose(1, 2).flatten(2))
        return update, snapshot, weights if output_attentions else None


class Gemma3DecoderLayer(nn.Module):
    """Normalize each sublayer on both sides of its transformation."""

    def __init__(self, config: Gemma3TextConfig):
        super().__init__()
        self.self_attn = Gemma3Attention(config)
        self.mlp = GatedMLP(config)
        self.input_layernorm = Gemma3RMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(config.dim, config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(config.dim, config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma3RMSNorm(config.dim, config.rms_norm_eps)

    def forward(self, states, phases, mask, prefix, output_attentions):
        delta, snapshot, weights = self.self_attn(
            self.input_layernorm(states), phases, mask, prefix, output_attentions,
        )
        states = states + self.post_attention_layernorm(delta)
        delta = self.mlp(self.pre_feedforward_layernorm(states))
        return states + self.post_feedforward_layernorm(delta), snapshot, weights


def _binary_mask(name, mask, batch, length, total, device):
    if mask is None:
        return None
    if (mask.shape not in ((batch, length), (batch, total)) or mask.device != device
            or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"Expected binary {name} covering the suffix or the complete history")
    return mask.bool()


def _attention_masks(config, length, key_mask, types, packed, bias_dtype):
    """Share one mask per attention type across all layers of that kind."""
    total = key_mask.size(1)
    device = key_mask.device
    image_pairs = None
    if types is not None:
        # Every text token separates consecutive runs of image tokens.
        groups = (~types).long().cumsum(-1).masked_fill(~types, -1)
        image_pairs = (groups[:, -length:, None] == groups[:, None, :]) & types[:, None, :]
        image_pairs = F.pad(image_pairs, (total - types.size(1), 0))[:, None]
    masks = {}
    for kind in set(config.layer_types):
        window = config.sliding_window if kind == "sliding_attention" else None
        if config.use_bidirectional_attention and window is None:
            visible = key_mask[:, None, None, :]
        elif config.use_bidirectional_attention:
            columns = torch.arange(total, device=device)
            visible = (columns[-length:, None] - columns).abs() <= window // 2
        else:
            visible = decoder_mask(length, total, device, window)
        if image_pairs is not None:
            visible = visible | image_pairs
        if packed is not None:
            visible = visible & packed
        visible = key_mask[:, None, None, :] & visible
        if bias_dtype is None:
            masks[kind] = visible
        else:
            # The additive bias preserves HF gradients even on completely
            # masked queries at the start of a left-padded row.
            bias = torch.zeros_like(visible, dtype=bias_dtype)
            masks[kind] = bias.masked_fill_(~visible, torch.finfo(bias_dtype).min)
    return masks


class Gemma3TextModelOutput(NamedTuple):
    """Optional cache and diagnostics alongside normalized token features."""

    last_hidden_state: Tensor
    past_key_values: Gemma3Cache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Gemma3TextModel(CheckpointDecoder):
    """Text backbone accepting scaled text lookups or merged vision/text inputs."""

    config_class = Gemma3TextConfig
    rotary_class = Gemma3RotaryEmbedding

    def __init__(self, config: Gemma3TextConfig):
        super().__init__(config)
        self._cache_owner = object()
        self.gradient_checkpointing = config.gradient_checkpointing
        self.embed_tokens = Gemma3TextScaledWordEmbedding(config.vocab_size, config.dim, config.pad_token_id)
        self.layers = nn.ModuleList(Gemma3DecoderLayer(config) for _ in range(config.layers))
        self.norm = Gemma3RMSNorm(config.dim, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.apply(self._initialize)

    @property
    def embedding(self) -> nn.Embedding:
        return self.embed_tokens

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def _retained(self, layer, kind):
        """Give a local layer exactly enough history for its next query.

        A slice can retain the whole original allocation. Materialize the
        surviving keys and values, including an empty history for window 1.
        The global layers still use absolute sequence length.
        """
        keep = self.config.sliding_window - 1
        if kind != "sliding_attention" or layer["key"].size(2) <= keep:
            return layer
        return {
            name: value[:, :, value.size(2) - keep:].clone(memory_format=torch.contiguous_format)
            for name, value in layer.items()
        }

    def compact(self, cache: DecoderCache) -> DecoderCache:
        """Trim an assembled prefix without modifying the prefix store."""
        self._offset(cache.batch_size, cache)
        layers = tuple(self._retained(layer, kind)
                       for layer, kind in zip(cache.layers, self.config.layer_types, strict=True))
        return replace(cache, layers=layers)

    def _offset(self, batch, cache):
        if cache is None:
            return 0
        kv = cache.kv if isinstance(cache, MultimodalCache) else cache
        if (not isinstance(kv, DecoderCache) or kv.owner is not self._cache_owner or kv.batch_size != batch
                or kv.length < 1 or len(kv.layers) != len(self.layers)):
            raise ValueError("Incompatible cache owner, batch or depth")
        return kv.length

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: MultimodalCache | DecoderCache | None = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        compact_cache: bool | None = None,
    ) -> Gemma3TextModelOutput:
        """Process a suffix, optionally retaining only the live local KV tail.

        Supply complete image runs in one call. Type 1 enables bidirectional
        visibility within each run. The optional 2-D mask covers the suffix or
        all keys. Default rotary coordinates count physical slots as in HF.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long):
                raise ValueError("Expected integer input_ids [batch,time]")
            states = self.embed_tokens(input_ids)
        else:
            states = inputs_embeds
        if (states.ndim != 3 or states.size(-1) != self.config.dim or not states.numel()
                or not states.is_floating_point()):
            raise ValueError("Expected nonempty floating inputs [batch,time,hidden_size]")
        batch, length, _ = states.shape
        device = states.device
        offset = self._offset(batch, past_key_values)
        if compact_cache is None:
            compact_cache = self.config.compact_cache
        if type(compact_cache) is not bool:
            raise ValueError("compact_cache must be a boolean")
        total = offset + length
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if (recompute or self.config.use_bidirectional_attention) and (offset or use_cache):
            raise ValueError("Recomputation and bidirectional text require a cache-free pass")

        mask = _binary_mask("attention_mask", attention_mask, batch, length, total, device)
        types = _binary_mask("token_type_ids", token_type_ids, batch, length, total, device)
        kv = past_key_values
        if isinstance(past_key_values, MultimodalCache):
            kv = past_key_values.kv
            previous = past_key_values.key_mask
            if previous.device != device or (mask is not None and mask.size(1) == total
                                             and not torch.equal(mask[:, :offset], previous)):
                raise ValueError("Attention mask disagrees with the cached prefix")
            suffix = mask[:, -length:] if mask is not None else previous.new_ones((batch, length))
            key_mask = torch.cat((previous, suffix), dim=1)
        elif mask is None:
            # Broadcast the unpadded mask across rows for the attention computation.
            key_mask = torch.ones(1, total, dtype=torch.bool, device=device)
        else:
            if mask.size(1) != total:
                raise ValueError("A raw DecoderCache requires a mask covering the full history")
            key_mask = mask

        packed = None
        if position_ids is None:
            position_ids = torch.arange(offset, total, device=device)[None]
        elif (position_ids.shape not in ((batch, length), (1, length)) or position_ids.device != device
              or position_ids.dtype not in (torch.long, torch.int32)):
            raise ValueError("Expected integer suffix position_ids")
        elif mask is None and kv is None and not use_cache:
            # HF treats a discontinuity in explicit training positions as a
            # packed sequence boundary when there is no padding mask.
            groups = F.pad(position_ids.diff().ne(1), (1, 0)).long().cumsum(-1)
            packed = groups[:, None, :, None] == groups[:, None, None, :]
        phases = self.rotary_emb(position_ids, states.dtype)
        eager = self.config.attention_backend == "eager" or output_attentions
        masks = _attention_masks(self.config, length, key_mask, types, packed, states.dtype if eager else None)
        history, attentions, snapshots = [], [], []
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                history.append(states)
            kind = self.config.layer_types[i]
            retained = offset
            if kv is not None and compact_cache and kind == "sliding_attention":
                retained = kv.layers[i]["key"].size(2)
                if retained not in (offset, min(offset, self.config.sliding_window - 1)):
                    raise ValueError("Incomplete local attention history")
            prefix = None if kv is None else LayerCache(kv.layers[i], retained)
            # Only the key axis is relative to the retained tail. Never
            # renumber the query position or reset the rotary phase.
            mask = masks[kind][..., offset - retained:]
            args = (states, phases[kind], mask, prefix, output_attentions)
            if recompute:
                from torch.utils.checkpoint import checkpoint

                states, snapshot, weights = checkpoint(layer, *args, use_reentrant=False)
            else:
                states, snapshot, weights = layer(*args)
            if use_cache:
                snapshots.append(self._retained(snapshot, kind) if compact_cache else snapshot)
            if output_attentions:
                attentions.append(weights)
        states = self.norm(states)
        if output_hidden_states:
            history.append(states)
        cache = None
        if use_cache:
            snapshot = DecoderCache(self._cache_owner, total, batch, tuple(snapshots))
            if not isinstance(past_key_values, MultimodalCache):
                key_mask = key_mask.expand(batch, total).clone()
            cache = Gemma3Cache(snapshot, key_mask, key_mask.sum(1))
        return Gemma3TextModelOutput(states, cache, tuple(history), tuple(attentions))

    def forward(self, input_ids: Tensor | None = None, *, inputs_embeds=None, attention_mask=None,
                token_type_ids=None, position_ids=None) -> Tensor:
        """Return the final normalized hidden states."""
        return self.inspect(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids,
        ).last_hidden_state

    @torch.no_grad()
    def decode_hidden(self, tokens, cache=None, **options) -> tuple[Tensor, DecoderCache]:
        """Use the ordinary CoAI KV contract for unpadded text decoding."""
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, **options)
        return result.last_hidden_state, result.past_key_values.kv


class Gemma3CausalLMOutput(NamedTuple):
    """Vocabulary scores, optional shifted loss and text decoder diagnostics."""

    logits: Tensor
    loss: Tensor | None
    past_key_values: Gemma3Cache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Gemma3Logits(nn.Linear):
    """Keep final logit capping in the projection used by generation and loss."""

    supports_tiled_projection = True

    def __init__(self, head: nn.Linear, cap: float):
        super().__init__(head.in_features, head.out_features, bias=False, device="meta")
        self.weight = head.weight
        self.cap = cap
        self.train(head.training)

    def forward(self, states: Tensor) -> Tensor:
        return torch.tanh(super().forward(states) / self.cap) * self.cap


class Gemma3ForCausalLM(RotaryForCausalLM):
    """Train and generate with the upstream model.* and lm_head.* key layout.

    inspect returns a Gemma3Cache. The inherited decode and chunked prefill
    methods expose its raw DecoderCache for CoAI's unpadded text harnesses.
    """

    config_class = Gemma3TextConfig
    backbone_class = Gemma3TextModel

    def __init__(self, config: Gemma3TextConfig):
        super().__init__(config)
        if config.final_logit_softcapping is not None:
            self.lm_head = Gemma3Logits(self.lm_head, config.final_logit_softcapping)

    def forward(self, input_ids: Tensor | None = None, *, inputs_embeds=None, attention_mask=None,
                token_type_ids=None, position_ids=None) -> Tensor:
        """Return full vocabulary logits for each token."""
        hidden = self.model(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids,
        )
        return self.lm_head(hidden)

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: MultimodalCache | DecoderCache | None = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        logits_to_keep: int = 0,
    ) -> Gemma3CausalLMOutput:
        """Project an optional suffix or compute next-token loss from all logits."""
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None and logits_to_keep:
            raise ValueError("Computing label loss requires all logits")
        result = self.model.inspect(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None if labels is None else next_token_loss(logits, labels)
        return Gemma3CausalLMOutput(logits, loss, result.past_key_values, result.hidden_states, result.attentions)

    def loss(self, tokens: Tensor, labels: Tensor | None = None, *, loss_fn=None, **options) -> Tensor:
        """Accept unshifted labels, optionally using the CoAI tiled causal loss."""
        targets = tokens if labels is None else labels
        if loss_fn is not None:
            return loss_fn.causal(self.encode(tokens, **options), self.lm_head, targets)
        return next_token_loss(self(tokens, **options), targets)

    def resize_token_embeddings(self, new_size: int, **options) -> nn.Embedding:
        """Preserve scaled lookup and the optional output cap after a vocabulary change."""
        table = super().resize_token_embeddings(new_size, **options)
        if isinstance(table, Gemma3TextScaledWordEmbedding):
            return table
        scaled = Gemma3TextScaledWordEmbedding(table.num_embeddings, table.embedding_dim,
                                               table.padding_idx, device="meta")
        scaled.weight = table.weight
        self.model.embed_tokens = scaled.train(table.training)
        if self.config.final_logit_softcapping is not None:
            self.lm_head = Gemma3Logits(self.lm_head, self.config.final_logit_softcapping)
        return scaled
