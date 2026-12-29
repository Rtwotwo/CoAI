"""Cohere2 decoder, grouped attention and parallel residual MLPs.

Architecture and parameter names follow Transformers 4.57.3.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere2/modeling_cohere2.py
https://huggingface.co/docs/transformers/en/model_doc/cohere2

The cache is immutable between calls. Local layers retain a physical suffix
and global layers retain the entire history. All layers use the same clock.
The same backbone accepts embedded multimodal sequences for Aya Vision.
"""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache, LayerCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....losses import linear_cross_entropy
from ....modeling_causal import CausalLanguageModel, history, validate_suffix
from ....modeling_utils import PreTrainedModel
from ....nn.attn.autoregressive import shared_prefix_attention, streamed_prefix_attention
from .configuration_cohere2 import Cohere2Config


class Cohere2Output(NamedTuple):
    """Hidden states plus optional immutable layer snapshots and diagnostics."""

    last_hidden_state: Tensor
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


def _initialize(module, std):
    if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv2d)):
        nn.init.normal_(module.weight, std=std)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()


class Cohere2PreTrainedModel(PreTrainedModel):
    """Load dense floating tensors using the local, strict checkpoint contract."""

    config_class = Cohere2Config
    embedding_key = None
    checkpoint_aliases = ()

    @property
    def has_lm_head(self):
        return self.embedding_key is not None

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Normalize historical keys before strict shape and tied-weight checks.

        Build on meta to avoid allocating a second full model during import.
        Nonpersistent rotary frequencies are computed directly on the input
        device, so assigning the checkpoint leaves no meta buffers behind.
        """
        state = {}
        for source, tensor in weights.items():
            if (not isinstance(tensor, Tensor) or tensor.layout != torch.strided
                    or not tensor.is_floating_point() or tensor.is_meta):
                raise ValueError("Expected materialized dense floating weights")
            name = source
            for old, new in cls.checkpoint_aliases:
                if source.startswith(old):
                    name = new + source[len(old):]
                    break
            if name in state:
                raise ValueError(f"Duplicate checkpoint key after conversion: {name}")
            state[name] = tensor
        tied = cls.embedding_key is not None and config.tie_word_embeddings
        if tied:
            embed, head = state.get(cls.embedding_key), state.get("lm_head.weight")
            if embed is None and head is None:
                raise ValueError("Missing vocabulary embedding")
            if embed is not None and head is not None and not torch.equal(embed, head):
                raise ValueError("Tied checkpoint tensors disagree")
            state[cls.embedding_key] = state["lm_head.weight"] = embed if embed is not None else head
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        if tied:
            model.lm_head.weight = model.embedding.weight
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory), assign_device=device), device=device)

    def save_safetensors(self, directory: str | Path, *, max_shard_bytes: int | None = None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class Cohere2LayerNorm(nn.Module):
    """Center the hidden state in FP32 and apply a learned scale without bias."""

    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.layer_norm_eps

    def forward(self, states):
        values = states.float()
        centered = values - values.mean(-1, keepdim=True)
        inv = torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.eps)
        return (centered * inv * self.weight.float()).to(states.dtype)


class Cohere2RotaryEmbedding(nn.Module):
    """Rotate adjacent scalar pairs in local attention layers only."""

    def __init__(self, config):
        super().__init__()
        self.width = config.head_dim
        self.theta = config.rope_theta

    def forward(self, positions: Tensor, dtype: torch.dtype):
        with torch.autocast(positions.device.type, enabled=False):
            exponent = torch.arange(0, self.width, 2, device=positions.device, dtype=torch.float32) / self.width
            omega = 1.0 / (self.theta ** exponent)
            angle = positions.float()[..., None] * omega
            return angle.cos().to(dtype)[:, None], angle.sin().to(dtype)[:, None]

    @staticmethod
    def rotate(states: Tensor, phases) -> Tensor:
        cosine, sine = phases
        left, right = states.float().unflatten(-1, (-1, 2)).unbind(-1)
        pair = torch.stack((left * cosine - right * sine, right * cosine + left * sine), dim=-1)
        return pair.flatten(-2).to(states.dtype)


class _TiledLayer:
    """Hold only the new projection tensors while a single layer reads old KV."""

    def __init__(self, reader):
        self.reader = reader
        self.current = {}


class _ArchiveLayer(LayerCache):
    """Retain full KV for a reusable prefix without widening query visibility."""


class Cohere2Attention(nn.Module):
    """Causal GQA with bounded score tiles and window-aware prefix eviction.

    A suffix longer than the sliding window still needs the old keys for
    its first queries. Restrict *each query* before evicting the oldest
    entries from the snapshot returned to the next call.
    """

    def __init__(self, config: Cohere2Config, layer: int):
        super().__init__()
        self.window = config.window(layer)
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.groups = self.heads // self.kv_heads
        self.scale = self.width ** -0.5
        self.chunk = config.query_chunk_size
        self.backend = config.attention_backend
        self.dropout = config.attention_dropout
        size, bias = config.hidden_size, config.attention_bias
        self.q_proj = nn.Linear(size, self.heads * self.width, bias=bias)
        self.k_proj = nn.Linear(size, self.kv_heads * self.width, bias=bias)
        self.v_proj = nn.Linear(size, self.kv_heads * self.width, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.width, size, bias=bias)

    def project(self, states: Tensor, phases):
        query = self.q_proj(states).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        key = self.k_proj(states).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        value = self.v_proj(states).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        if self.window is not None:
            query = Cohere2RotaryEmbedding.rotate(query, phases)
            key = Cohere2RotaryEmbedding.rotate(key, phases)
        return query, key, value

    def _read(self, query, key, value, visible, diagnostics):
        if self.groups > 1:
            key = key.repeat_interleave(self.groups, dim=1)
            value = value.repeat_interleave(self.groups, dim=1)
        keep = visible.any(-1, keepdim=True)
        # An empty row must have a finite softmax and exactly zero output.
        safe = visible | ~keep
        dropout = self.dropout if self.training else 0.0
        if self.backend == "sdpa" and not diagnostics:
            mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=safe, dropout_p=dropout)
            return mixed.masked_fill(~keep, 0), None
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        weights = F.softmax(scores.masked_fill(~safe, -torch.inf), -1, dtype=torch.float32)
        weights = weights.to(query.dtype).masked_fill(~keep, 0)
        return F.dropout(weights, dropout, self.training) @ value, weights

    def forward(self, states, phases, mask, cache, diagnostics):
        query, key, value = self.project(states, phases)
        if isinstance(cache, _TiledLayer):
            cache.current.update(key=key, value=value)
            mixed = streamed_prefix_attention(
                query, key, value, mask, cache.reader, window=self.window, query_tile=self.chunk,
            )
            return self.o_proj(mixed.transpose(1, 2).flatten(2)), None
        key, value = history(key, value, cache, None if isinstance(cache, _ArchiveLayer) else self.window)
        time, total = query.size(2), key.size(2)
        previous = total - time
        live = mask[:, -total:]
        pieces, maps = [], []
        for start in range(0, time, self.chunk):
            end = min(start + self.chunk, time)
            right = previous + end
            left = 0 if self.window is None else max(0, previous + start + 1 - self.window)
            positions = torch.arange(previous + start, right, device=query.device)
            columns = torch.arange(left, right, device=query.device)
            distance = positions[:, None] - columns[None, :]
            enabled = distance >= 0
            if self.window is not None:
                enabled &= distance < self.window
            visible = enabled[None, None] & live[:, None, None, left:right]
            out, weights = self._read(
                query[:, :, start:end], key[:, :, left:right], value[:, :, left:right], visible, diagnostics,
            )
            pieces.append(out)
            if diagnostics:
                maps.append(F.pad(weights, (left, total - right)))
        mixture = torch.cat(pieces, dim=2).transpose(1, 2).flatten(2)
        return self.o_proj(mixture), torch.cat(maps, dim=2) if diagnostics else None

    def branches(self, states, phases, prefix, mask, valid, tile_size):
        """Fold candidate queries into shared KV reads without copying a prefix."""
        batch, choices, _ = valid.shape
        projections = self.project(states, phases)
        keys = prefix["key"]
        origin = mask.size(1) - keys.size(2)
        values = shared_prefix_attention(
            *(x.unflatten(0, (batch, choices)) for x in projections),
            keys, prefix["value"], prefix_mask=mask[:, origin:], suffix_mask=valid,
            tile_size=tile_size, window=self.window, window_prefix=True, scale=self.scale,
        )
        return self.o_proj(values.flatten(0, 1).transpose(1, 2).flatten(2))


class Cohere2MLP(nn.Module):
    """Gated feed-forward projection over the same input as attention."""

    def __init__(self, config):
        super().__init__()
        self.activation = config.hidden_act
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, states):
        gate = self.gate_proj(states)
        if self.activation == "silu":
            gate = F.silu(gate)
        else:
            gate = F.gelu(gate, approximate="tanh" if self.activation == "gelu_pytorch_tanh" else "none")
        return self.down_proj(gate * self.up_proj(states))


class Cohere2DecoderLayer(nn.Module):
    """One pre-norm followed by parallel attention and feed-forward residuals."""

    attention_class = Cohere2Attention

    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = Cohere2LayerNorm(config)
        self.self_attn = self.attention_class(config, index)
        self.mlp = Cohere2MLP(config)

    def forward(self, states, phases, valid, cache, diagnostics):
        normalized = self.input_layernorm(states)
        mixed, weights = self.self_attn(normalized, phases, valid, cache, diagnostics)
        return states + mixed + self.mlp(normalized), weights


def _valid_mask(mask, batch, time, device):
    if mask is None:
        return torch.ones(batch, time, dtype=torch.bool, device=device)
    if mask.shape != (batch, time) or mask.device != device:
        raise ValueError("Mask must align with the full physical sequence")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected a binary attention mask")
    return mask.bool()


class Cohere2Model(Cohere2PreTrainedModel):
    """Decoder accepting either vocabulary IDs or already merged visual features."""

    layer_class = Cohere2DecoderLayer

    def __init__(self, config):
        super().__init__(config)
        self._owner = object()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.num_hidden_layers))
        self.norm = Cohere2LayerNorm(config)
        self.rotary_emb = Cohere2RotaryEmbedding(config)
        self.apply(lambda module: _initialize(module, config.initializer_range))

    @property
    def embedding(self):
        return self.embed_tokens

    @property
    def blocks(self):
        return self.layers

    @torch.no_grad()
    def _stream_suffix(self, states, mask, positions, reader):
        """Read a tree prefix a layer at a time and return only new KV columns.

        The result is private to prefix insertion. It cannot be supplied
        as an ordinary decoder cache because it omits the parent columns.
        """
        if self.training:
            raise ValueError("Streamed prefix prefill requires evaluation mode")
        batch, width, hidden = states.shape
        if (reader.owner is not self._owner or hidden != self.config.hidden_size
                or mask.shape != (batch, reader.length + width) or positions.shape != (batch, width)
                or mask.size(1) > self.config.max_position_embeddings):
            raise ValueError("Mismatched streamed prefix geometry or decoder owner")
        phases = self.rotary_emb(positions, states.dtype)
        projections = []
        for index, layer in enumerate(self.layers):
            cache = _TiledLayer(reader.for_layer(index))
            states, _ = layer(states, phases, mask, cache, False)
            projections.append(cache.current)
        return self.norm(states), self._owner, tuple(projections)

    def validate_cache(self, cache, batch, *, compact_cache=True):
        """Reject foreign or malformed histories before the first attention projection."""
        if cache is None:
            return 0
        if (not isinstance(cache, DecoderCache) or cache.owner is not self._owner
                or cache.batch_size != batch or len(cache.layers) != len(self.layers)):
            raise ValueError("Foreign decoder snapshot or inconsistent batch size")
        cfg = self.config
        sizes = cfg.retained_tokens(cache.length) if compact_cache else (cache.length,) * len(self.layers)
        for layer, length in zip(cache.layers, sizes):
            size = (batch, cfg.num_key_value_heads, length, cfg.head_dim)
            for name in ("key", "value"):
                tensor = layer.get(name)
                if (not isinstance(tensor, Tensor) or tensor.shape != size
                        or tensor.device != self.embed_tokens.weight.device):
                    raise ValueError("Inconsistent layer KV geometry")
        return cache.length

    def inspect(
        self, input_ids=None, *, inputs_embeds=None, attention_mask=None, position_ids=None,
        past_key_values=None, use_cache=False, output_hidden_states=False, output_attentions=False,
        compact_cache=True,
    ) -> Cohere2Output:
        """Run one suffix, optionally returning every residual and attention map.

        attention_mask covers both the cached prefix and the new suffix.
        position_ids cover only the suffix. Padding never changes the physical
        distance used to decide which keys lie inside the local window.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            validate_suffix(input_ids, 0, self.config.max_position_embeddings)
            if ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any():
                raise ValueError("Input ID outside the vocabulary")
            inputs_embeds = self.embed_tokens(input_ids)
        if (inputs_embeds.ndim != 3 or not inputs_embeds.numel()
                or inputs_embeds.size(-1) != self.config.hidden_size or not inputs_embeds.is_floating_point()
                or inputs_embeds.device != self.embed_tokens.weight.device):
            raise ValueError("Expected floating embeddings [batch, time, hidden_size] on the model device")
        states = inputs_embeds
        batch, time, _ = states.shape
        offset = self.validate_cache(past_key_values, batch, compact_cache=compact_cache)
        total = offset + time
        if total > self.config.max_position_embeddings:
            raise ValueError("Context length exceeds the configured position limit")
        mask = _valid_mask(attention_mask, batch, total, states.device)
        if position_ids is None:
            position_ids = torch.arange(offset, total, device=states.device)[None]
        elif (position_ids.shape not in ((1, time), (batch, time)) or position_ids.device != states.device
              or position_ids.dtype not in (torch.int32, torch.long) or (position_ids < 0).any()):
            raise ValueError("Expected nonnegative integer suffix positions")
        phases = self.rotary_emb(position_ids, states.dtype)
        residuals, weights, snapshots = [], [], []
        recompute = self.training and self.config.gradient_checkpointing
        if recompute and (use_cache or past_key_values is not None):
            raise ValueError("Activation checkpointing requires a cache-free training pass")
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                residuals.append(states)
            cache = None
            if use_cache or past_key_values is not None:
                previous = {} if past_key_values is None else past_key_values.layers[index]
                kind = LayerCache if compact_cache else _ArchiveLayer
                cache = kind(previous, offset)
            if recompute:
                states, scores = checkpoint(layer, states, phases, mask, None, output_attentions, use_reentrant=False)
            else:
                states, scores = layer(states, phases, mask, cache, output_attentions)
            if use_cache:
                snapshots.append(cache.current)
            if output_attentions:
                weights.append(scores)
        states = self.norm(states)
        if output_hidden_states:
            residuals.append(states)
        kv = DecoderCache(self._owner, total, batch, tuple(snapshots)) if use_cache else None
        return Cohere2Output(states, kv, tuple(residuals), tuple(weights))

    def forward(self, input_ids=None, **kwargs):
        return self.inspect(input_ids, **kwargs).last_hidden_state

    @torch.no_grad()
    def decode_hidden(self, tokens, cache=None):
        result = self.inspect(tokens, past_key_values=cache, use_cache=True)
        return result.last_hidden_state, result.past_key_values

    def branches(self, tokens, cache, valid, tile_size):
        """Score text continuations against one physical multimodal prefix per row."""
        batch, choices, time = tokens.shape
        self.validate_cache(cache.kv, batch)
        if cache.length + time > self.config.max_position_embeddings:
            raise ValueError("Candidate exceeds the context limit")
        positions = cache.next_position[:, None, None] + valid.long().cumsum(-1) - 1
        states = self.embed_tokens(tokens.flatten(0, 1))
        phases = self.rotary_emb(positions.masked_fill(~valid, 1).flatten(0, 1), states.dtype)
        for layer, prefix in zip(self.layers, cache.kv.layers):
            norm = layer.input_layernorm(states)
            mixed = layer.self_attn.branches(norm, phases, prefix, cache.key_mask, valid, tile_size)
            states = states + mixed + layer.mlp(norm)
        return self.norm(states).unflatten(0, (batch, choices))


class Cohere2LMHead(nn.Linear):
    """Keep logit scaling inside the projection for chunked evaluation."""

    def __init__(self, config):
        super().__init__(config.hidden_size, config.vocab_size, bias=False)
        self.scale = config.logit_scale

    def forward(self, hidden):
        return F.linear(hidden, self.weight) * self.scale


class Cohere2ForCausalLM(Cohere2PreTrainedModel, CausalLanguageModel):
    """Causal LM with scaled logits, optional tied embeddings and streaming decode."""

    backbone_class = Cohere2Model
    embedding_key = "model.embed_tokens.weight"

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = Cohere2LMHead(config)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            _initialize(self.lm_head, config.initializer_range)

    @property
    def backbone(self):
        return self.model

    def forward(self, input_ids=None, **kwargs):
        return self.lm_head(self.model(input_ids, **kwargs))

    def loss(self, tokens, labels=None, *, attention_mask=None, vocab_chunk_size=None):
        """Shift once, ignoring padded transitions and explicit -100 labels."""
        labels = tokens if labels is None else labels
        if tokens.ndim != 2 or tokens.size(1) < 2 or labels.shape != tokens.shape:
            raise ValueError("Expected aligned tokens and labels with at least two positions")
        mask = _valid_mask(attention_mask, *tokens.shape, tokens.device)
        hidden = self.model(tokens, attention_mask=mask)[:, :-1]
        target = labels[:, 1:].long().masked_fill(~(mask[:, :-1] & mask[:, 1:]), -100)
        if vocab_chunk_size is not None:
            return linear_cross_entropy(hidden * self.config.logit_scale, self.lm_head.weight, target,
                                        vocab_chunk_size=vocab_chunk_size)
        scores = self.lm_head(hidden).float().flatten(0, 1)
        loss = F.cross_entropy(scores, target.flatten(), reduction="sum")
        return loss / target.ne(-100).sum().clamp_min(1)
