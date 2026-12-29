"""Llama 3.2 Vision with fixed image memory and autoregressive text KV.

Architecture and fully masked row semantics
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py
Parameter names and tensor layouts
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py

Images do not occupy language KV columns beyond their input markers.
Instead, selected layers use gated cross-attention to attend to an
independent, stationary memory. Self-attention layers reuse CoAI's
native Llama GQA, SwiGLU, RMSNorm and causal decoder implementation.
"""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.prefix.profiling import measured
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from ....nn.attn.autoregressive import shared_prefix_attention, tiled_causal_attention
from ....nn.attn.cross import expand_cross_heads, indexed_cross_attention
from ...lm.llama.modeling_llama import (
    LlamaDecoderLayer, LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding,
)
from .configuration_mllama import MllamaConfig
from .memory import MllamaCache, MllamaVisionMemory, pack_tiles
from .processing_mllama import image_routes
from .vision import MllamaVisionModel


class MllamaOutput(NamedTuple):
    """Last text states and diagnostics in physical text order."""

    last_hidden_state: Tensor
    past_key_values: MllamaCache | None
    position_ids: Tensor
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor | None, ...]


def _initialize(module, deviation):
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding)):
        nn.init.normal_(module.weight, std=deviation)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


class MllamaPreTrainedModel(PreTrainedModel):
    """Strict floating-point import, including earlier nested language checkpoints."""

    config_class = MllamaConfig
    has_lm_head = False

    @property
    def embedding(self):
        backbone = self.model if self.has_lm_head else self
        return backbone.language_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        state = {}
        for name, value in weights.items():
            if not isinstance(value, Tensor) or value.is_meta or not value.is_floating_point():
                raise ValueError("Only materialized floating-point Mllama weights are supported")
            if cls.has_lm_head:
                for source, target in (
                    ("language_model.model.", "model.language_model."),
                    ("vision_model.", "model.vision_model."),
                    ("multi_modal_projector.", "model.multi_modal_projector."),
                    ("language_model.lm_head.", "lm_head."),
                ):
                    if name.startswith(source):
                        name = target + name[len(source):]
                        break
            if name in state:
                raise ValueError(f"Duplicate Mllama checkpoint entry {name}")
            state[name] = value
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(device).eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory))
        return cls.from_state_dict(config, weights, device=device)

    def save_safetensors(self, directory: str | Path, *, max_shard_bytes: int | None = None):
        """Export both towers and their untied text head to one local checkpoint."""
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class MllamaCrossAttention(nn.Module):
    """Normalized grouped queries over a static image sequence.

    No rotary angles are applied to image keys. Their geometry is already
    supplied by the tile and patch embeddings. The query chunk size limits
    scratch space for long questions, including the expanded route mask.
    """

    def __init__(self, config):
        super().__init__()
        text = config.text_config
        self.heads = text.num_attention_heads
        self.kv_heads = text.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.width = text.head_dim
        self.dropout = text.dropout
        self.patches = config.vision_config.patches_per_tile
        self.chunk = config.cross_query_chunk_size
        self.backend = config.attention_backend
        self.q_proj = nn.Linear(text.hidden_size, self.heads * self.width, bias=False)
        self.k_proj = nn.Linear(text.hidden_size, self.kv_heads * self.width, bias=False)
        self.v_proj = nn.Linear(text.hidden_size, self.kv_heads * self.width, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, text.hidden_size, bias=False)
        self.q_norm = LlamaRMSNorm(self.width, text.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(self.width, text.rms_norm_eps)

    def project_memory(self, features: Tensor) -> dict[str, Tensor]:
        """Compute normalized image keys and values once per cross layer."""
        key = self.k_proj(features).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        value = self.v_proj(features).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        return {"key": self.k_norm(key), "value": value}

    def _read(self, query, key, value, route, return_attention):
        # Replicate tile visibility only for the current query chunk.
        # A route shared by all candidate tokens keeps a singleton query axis.
        active = route.any(-1, keepdim=True)[:, None]
        mask = route.repeat_interleave(self.patches, dim=-1)[:, None]
        # Avoid all-negative-infinity softmax rows on older SDPA kernels.
        # Zero the resulting attention update *and* the subsequent MLP.
        safe = mask | ~active
        drop = self.dropout if self.training else 0.
        if self.backend == "sdpa" and not return_attention:
            out = F.scaled_dot_product_attention(query, key, value, attn_mask=safe, dropout_p=drop)
            return out.masked_fill(~active, 0), None
        scores = (query @ key.transpose(-2, -1)) * self.width ** -0.5
        weights = F.softmax(scores.masked_fill(~safe, -torch.inf), -1, dtype=torch.float32).to(query.dtype)
        weights = weights.masked_fill(~active, 0.)
        out = F.dropout(weights, p=drop, training=self.training) @ value
        return out, weights if return_attention else None

    def forward(self, states, projected, route, output_attentions):
        key, value = projected["key"], projected["value"]
        query = self.q_proj(states).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        query = self.q_norm(query)
        index = projected.get("tile_index")
        if index is not None:
            if key.size(1) != self.kv_heads:
                raise ValueError("Invalid indexed image head count")
            if output_attentions or self.training or index.block_size >= route.size(-1):
                # Diagnostics need every weight. A single block can directly
                # reuse the ordinary SDPA path with private gathered operands.
                key = index.materialize(key, self.patches)
                value = index.materialize(value, self.patches)
            else:
                outputs = []
                for start in range(0, states.size(1), self.chunk):
                    span = slice(start, start + self.chunk)
                    visibility = route if route.size(1) == 1 else route[:, span]
                    outputs.append(indexed_cross_attention(
                        query[:, :, span], key, value, index, visibility, patches=self.patches,
                    ))
                mixed = torch.cat(outputs, dim=2).transpose(1, 2).flatten(2)
                return self.o_proj(mixed), None
        if (key.shape != value.shape or key.size(0) != len(states) or key.size(1) != self.kv_heads
                or key.size(2) != self.patches * route.size(-1) or key.size(-1) != self.width
                or query.device != key.device or key.dtype != query.dtype or value.dtype != key.dtype):
            raise ValueError("Invalid image KV shape, device or precision")
        if self.groups > 1:
            key = expand_cross_heads(key, self.groups)
            value = expand_cross_heads(value, self.groups)
        chunks, diagnostics = [], []
        for start in range(0, states.size(1), self.chunk):
            span = slice(start, start + self.chunk)
            visibility = route if route.size(1) == 1 else route[:, span]
            output, weights = self._read(query[:, :, span], key, value, visibility, output_attentions)
            chunks.append(output)
            if output_attentions:
                diagnostics.append(weights)
        mixed = torch.cat(chunks, dim=2).transpose(1, 2).flatten(2)
        attention = torch.cat(diagnostics, dim=2) if diagnostics else None
        return self.o_proj(mixed), attention


class MllamaCrossDecoderLayer(nn.Module):
    """Text residual block with independently gated attention and feed-forward paths.

    Both gates initialize to zero. This keeps the language backbone intact
    at the beginning of adapter training. A zero gate still receives a
    gradient. Tests comparing image influence use nonzero learned gates.
    """

    def __init__(self, config, geometry):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(geometry.hidden_size, geometry.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(geometry.hidden_size, geometry.rms_norm_eps)
        self.cross_attn = MllamaCrossAttention(config)
        self.mlp = LlamaMLP(geometry)
        self.cross_attn_attn_gate = nn.Parameter(torch.zeros(1))
        self.cross_attn_mlp_gate = nn.Parameter(torch.zeros(1))

    def forward(self, states, projected, route, output_attentions=False):
        update, weights = self.cross_attn(
            self.input_layernorm(states), projected, route, output_attentions,
        )
        states = states + self.cross_attn_attn_gate.tanh() * update
        delta = self.mlp(self.post_attention_layernorm(states))
        delta = delta.masked_fill(~route.any(-1, keepdim=True), 0.)
        return states + self.cross_attn_mlp_gate.tanh() * delta, weights


class MllamaSelfDecoderLayer(LlamaDecoderLayer):
    """Preserve the Llama checkpoint layout while bounding padded SDPA masks.

    A dense validity matrix grows quadratically for long, uneven questions.
    Tiling operates on the projected heads, after rotary encoding and before
    the output projection. Each layer still appends to its grouped cache once.
    """

    def __init__(self, geometry, index, tile_size):
        super().__init__(geometry, index)
        self.tile_size = tile_size

    def forward(
        self, states, phases, *, prefix, offset, use_cache, output_attentions, attention_mask,
    ):
        attention = self.self_attn
        # Keep unpadded square prefill on fused causal SDPA. Diagnostic
        # weights require the complete matrix and use the parent path.
        if (self.tile_size is None or states.size(1) <= self.tile_size or attention_mask is None
                or output_attentions or attention.backend != "sdpa"):
            return super().forward(
                states, phases, prefix=prefix, offset=offset, use_cache=use_cache,
                output_attentions=output_attentions, attention_mask=attention_mask,
            )
        q, k, v = attention.project(self.input_layernorm(states), phases)
        if offset:
            k, v = attention._append(k, v, prefix, offset)
        snapshot = attention._snapshot(k, v) if use_cache else {}
        heads = tiled_causal_attention(
            q, k, v, key_mask=attention_mask, tile_size=self.tile_size,
            scale=attention.scaling, dropout_p=attention.dropout if self.training else 0.,
        )
        states = states + attention.o_proj(heads.transpose(1, 2).flatten(2))
        states = states + self.mlp(self.post_attention_layernorm(states))
        return states, snapshot, None, None


class MllamaTextModel(nn.Module):
    """Alternate causal text layers with the configured visual adapters."""

    def __init__(self, config: MllamaConfig):
        super().__init__()
        self.config = config
        text = config.text_config
        geometry = text.decoder_config(config.attention_backend)
        self.owner = object()
        self.embed_tokens = nn.Embedding(text.vocab_size + 8, text.hidden_size, text.pad_token_id)
        self.cross = frozenset(text.cross_attention_layers)
        self.layers = nn.ModuleList(
            MllamaCrossDecoderLayer(config, geometry) if i in self.cross
            else MllamaSelfDecoderLayer(geometry, i, config.text_query_chunk_size)
            for i in range(text.num_hidden_layers)
        )
        self.norm = LlamaRMSNorm(text.hidden_size, text.rms_norm_eps)
        self.geometry = geometry

    def phases(self, positions, dtype):
        # Reconstruct the small frequency table directly on the target
        # device. This preserves FP32 angles after casting model weights and
        # avoids nonpersistent buffers on the meta-device import path.
        with torch.device(positions.device), torch.autocast(device_type=positions.device.type, enabled=False):
            return LlamaRotaryEmbedding(self.geometry)(positions, dtype)

    def project_memory(self, features):
        return tuple(
            layer.cross_attn.project_memory(features) if i in self.cross else {}
            for i, layer in enumerate(self.layers)
        )

    def forward(
        self, ids, positions, valid, previous, memory, route, *,
        use_cache, output_hidden_states, output_attentions,
    ):
        states = self.embed_tokens(ids)
        phases = self.phases(positions, states.dtype)
        offset = previous.length if previous is not None else 0
        recompute = self.config.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (use_cache or previous is not None):
            raise ValueError("Checkpointed training requires a cache-free forward pass")
        # The language causal mask counts text slots, including the single
        # image marker per image, never the number of visual patches.
        implicit = (offset == 0 or ids.size(1) == 1) and valid.all()
        mask = None if implicit else valid
        history, snapshots, diagnostics = [], [], []
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                history.append(states)
            probability, snapshot = None, {}
            if index in self.cross:
                if memory is not None:
                    args = (states, memory.projected(index), route, output_attentions)
                    if recompute:
                        states, probability = checkpoint(layer, *args, use_reentrant=False)
                    else:
                        states, probability = layer(*args)
            else:
                options = dict(
                    prefix=previous.layers[index] if previous is not None else None,
                    offset=offset, use_cache=use_cache, output_attentions=output_attentions, attention_mask=mask,
                )
                if recompute:
                    states, snapshot, probability, _ = checkpoint(
                        layer, states, phases, use_reentrant=False, **options,
                    )
                else:
                    states, snapshot, probability, _ = layer(states, phases, **options)
            if use_cache:
                snapshots.append(snapshot)
            if output_attentions:
                diagnostics.append(probability)
        states = self.norm(states)
        if output_hidden_states:
            history.append(states)
        kv = DecoderCache(self.owner, valid.size(1), len(states), tuple(snapshots)) if use_cache else None
        return states, kv, tuple(history), tuple(diagnostics)

    def branches(self, tokens, valid, cache, tile_size):
        """Read both fixed memories without forking them for every answer.

        Self-attention keeps sibling suffixes separate. Cross-attention folds
        sibling queries together because they all share the same image route
        and there is no interaction between two cross-attention queries.
        """
        batch, choices, time = tokens.shape
        states = self.embed_tokens(tokens.flatten(0, 1))
        position = cache.next_position[:, None, None] + valid.long().cumsum(-1) - 1
        phases = self.phases(position.masked_fill(~valid, 0).flatten(0, 1), states.dtype)
        for index, layer in enumerate(self.layers):
            if index in self.cross:
                if cache.memory is not None:
                    packed = states.reshape(batch, choices * time, -1)
                    packed, _ = layer(packed, cache.memory.projected(index), cache.last_route[:, None])
                    states = packed.reshape(batch * choices, time, -1)
                continue
            history = cache.kv.layers[index]
            attention = layer.self_attn
            projected = attention.project(layer.input_layernorm(states), phases)
            mixed = shared_prefix_attention(
                *(x.unflatten(0, (batch, choices)) for x in projected),
                history["key"], history["value"], prefix_mask=cache.key_mask,
                suffix_mask=valid, tile_size=tile_size,
            )
            output = mixed.flatten(0, 1).transpose(1, 2).flatten(2)
            states = states + attention.o_proj(output)
            states = states + layer.mlp(layer.post_attention_layernorm(states))
        return self.norm(states).unflatten(0, (batch, choices))


def _valid(ids, mask, previous=None):
    """Allow a suffix mask or a full mask with unchanged historical visibility."""
    if mask is None:
        return torch.ones_like(ids, dtype=torch.bool)
    if (mask.ndim != 2 or mask.size(0) != len(ids) or mask.device != ids.device
            or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError("Expected a binary padding mask on the input device")
    mask = mask.bool()
    if previous is not None and mask.size(1) == previous.length + ids.size(1):
        if not torch.equal(mask[:, :previous.length], previous.key_mask):
            raise ValueError("Cannot change an already cached attention mask")
        mask = mask[:, previous.length:]
    if mask.shape != ids.shape:
        raise ValueError("Padding mask must match the new input IDs")
    return mask


def _last(valid):
    columns = torch.arange(valid.size(1), device=valid.device)
    return columns.masked_fill(~valid, -1).amax(1)


class MllamaModel(MllamaPreTrainedModel):
    """A causal decoder with separately projected, optionally compact vision KV.

    Each prompt supplies pixels, a prepared visual memory or neither.
    The image router accepts an explicit mask or derives it from the text.
    A cached call appends text only. For a different question retain the
    image memory and start a fresh text prefill.
    """

    def __init__(self, config: MllamaConfig):
        super().__init__(config)
        self.vision_model = MllamaVisionModel(config)
        self.language_model = MllamaTextModel(config)
        self.multi_modal_projector = nn.Linear(config.vision_config.vision_output_dim, config.text_config.hidden_size)
        self.vision_model.apply(lambda m: _initialize(m, config.vision_config.initializer_range))
        for module in (self.language_model, self.multi_modal_projector):
            module.apply(lambda m: _initialize(m, config.text_config.initializer_range))

    def _encode(self, pixel_values, aspect_ratio_ids, aspect_ratio_mask, compact, revision):
        if pixel_values.device != self.embedding.weight.device:
            raise ValueError("Move the packed pixels to the model device")
        features = self.vision_model(pixel_values, aspect_ratio_ids, aspect_ratio_mask)
        active = aspect_ratio_mask.bool() & (aspect_ratio_ids[..., None] > 0)
        selected, slots = pack_tiles(features, active, compact)
        projected = self.multi_modal_projector(selected)
        layers = self.language_model.project_memory(projected)
        return MllamaVisionMemory(
            self.language_model.owner, layers, active, slots, self.config.vision_config.patches_per_tile, revision,
        )

    @torch.no_grad()
    def prepare_images(
        self, pixel_values: Tensor, aspect_ratio_ids: Tensor, aspect_ratio_mask: Tensor,
        *, compact: bool | None = None,
    ) -> MllamaVisionMemory:
        """Run vision and every cross-layer key/value projection once, without text."""
        if any(m.training for m in self.modules()):
            raise ValueError("Preparing reusable image memory requires eval mode")
        if compact is None:
            compact = self.config.compact_memory
        return self._encode(pixel_values, aspect_ratio_ids, aspect_ratio_mask, compact, model_revision(self))

    def _check_ids(self, ids):
        if (ids.ndim != 2 or not ids.numel() or ids.device != self.embedding.weight.device
                or ids.dtype not in (torch.int32, torch.long)):
            raise ValueError("Expected integer input IDs [batch, time] on the model device")
        if ((ids < 0) | (ids >= self.config.vocab_size + 8)).any():
            raise ValueError("Input IDs must belong to the input embedding table")

    def _check_memory(self, memory, batch, revision):
        if (not isinstance(memory, MllamaVisionMemory) or memory.owner is not self.language_model.owner
                or len(memory.tile_mask) != batch or memory.tile_mask.device != self.embedding.weight.device
                or len(memory.layers) != len(self.language_model.layers)):
            raise ValueError("Visual memory belongs to a different model, batch or device")
        if memory.revision != revision:
            raise ValueError("Visual memory is stale after a model or precision update")

    def _check_snapshot(self, cache, batch, revision):
        if (not isinstance(cache, MllamaCache) or cache.kv.owner is not self.language_model.owner
                or cache.kv.batch_size != batch or cache.key_mask.device != self.embedding.weight.device
                or len(cache.kv.layers) != len(self.language_model.layers)):
            raise ValueError("Text snapshot belongs to a different model, batch or device")
        if cache.revision != revision:
            raise ValueError("Text snapshot is stale after a model or precision update")
        if cache.memory is not None:
            self._check_memory(cache.memory, batch, revision)

    @measured("image_routing")
    def _routes(self, ids, valid, memory, supplied):
        if memory is None:
            if supplied is not None or ((ids == self.config.image_token_id) & valid).any():
                raise ValueError("Image markers and cross masks require visual memory")
            return None
        if supplied is None:
            return image_routes(
                ids, valid, memory.tile_mask, self.config.image_token_id, slot_ids=memory.slot_ids,
            )
        standard = image_routes(ids, valid, memory.tile_mask, self.config.image_token_id)
        if (supplied.shape != standard.shape or supplied.device != ids.device
                or (supplied.bool() & ~standard).any()):
            raise ValueError("Cross-attention mask cannot reveal future or unavailable images")
        return memory.route(supplied)

    def inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        pixel_values: Tensor | None = None, aspect_ratio_ids: Tensor | None = None,
        aspect_ratio_mask: Tensor | None = None, cross_attention_mask: Tensor | None = None,
        memory: MllamaVisionMemory | None = None, past_key_values: MllamaCache | None = None,
        use_cache: bool = False, output_hidden_states: bool = False, output_attentions: bool = False,
    ) -> MllamaOutput:
        """Compute a full prompt or a causal continuation with optional diagnostics."""
        self._check_ids(input_ids)
        past = past_key_values
        revision = model_revision(self) if use_cache or past is not None or memory is not None else None
        if past is not None:
            self._check_snapshot(past, len(input_ids), revision)
        valid = _valid(input_ids, attention_mask, past)
        pixels = (pixel_values, aspect_ratio_ids, aspect_ratio_mask)
        if past is not None:
            if memory is not None or cross_attention_mask is not None or any(x is not None for x in pixels):
                raise ValueError("A text continuation cannot replace its image memory or routing")
            if ((input_ids >= self.config.vocab_size) & valid).any():
                raise ValueError("Append output-vocabulary text tokens only")
            visible, positions, cursor = past.extend(valid)
            memory = past.memory
            route = None if memory is None else past.last_route[:, None, :] & valid[:, :, None]
            last_route = past.last_route
            previous = past.kv
        else:
            if not valid.any(1).all():
                raise ValueError("A prompt must contain at least one valid token per row")
            if memory is not None:
                if self.training:
                    raise ValueError("Pass pixels for training so gradients reach the image tower")
                if any(x is not None for x in pixels):
                    raise ValueError("Provide either prepared memory or the original pixels")
                self._check_memory(memory, len(input_ids), revision)
                if memory.decode_only:
                    raise ValueError("Decode-only visual memory cannot start a new prompt")
            elif any(x is not None for x in pixels):
                if not all(x is not None for x in pixels) or pixel_values.size(0) != len(input_ids):
                    raise ValueError("Supply aligned pixels, aspect ratio IDs and a tile mask")
                memory = self._encode(*pixels, self.config.compact_memory, revision)
            route = self._routes(input_ids, valid, memory, cross_attention_mask)
            last_route = None
            if use_cache and route is not None:
                rows = torch.arange(len(input_ids), device=input_ids.device)
                last_route = route[rows, _last(valid)]
            visible = valid
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 0)
            cursor = valid.sum(1)
            previous = None

        states, kv, hidden, attention = self.language_model(
            input_ids, positions, visible, previous, memory, route, use_cache=use_cache,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions,
        )
        snapshot = None
        if use_cache:
            snapshot = MllamaCache(kv, visible.clone(), cursor.clone(), memory, last_route, revision)
        return MllamaOutput(states, snapshot, positions, hidden, attention)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class MllamaForConditionalGeneration(MllamaPreTrainedModel):
    """Answer-only tuning and generation with a strictly text-sized output head.

    Image markers belong to the extra input embedding rows. The LM head
    deliberately has no weight for any input-only symbol and cannot emit it.
    """

    has_lm_head = True

    def __init__(self, config: MllamaConfig):
        super().__init__(config)
        self.model = MllamaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        _initialize(self.lm_head, config.text_config.initializer_range)

    def forward(self, input_ids: Tensor, **inputs):
        return self.lm_head(self.model(input_ids, **inputs))

    def prepare_images(
        self, pixel_values, aspect_ratio_ids, aspect_ratio_mask, *, compact=None,
    ) -> MllamaVisionMemory:
        """Build independent visual KV for repeated questions without language prefill."""
        return self.model.prepare_images(pixel_values, aspect_ratio_ids, aspect_ratio_mask, compact=compact)

    def loss(
        self, input_ids: Tensor, labels: Tensor, *, attention_mask: Tensor | None = None,
        vocab_chunk_size: int | None = None, token_chunk_size: int = 256, **inputs,
    ):
        """Shift targets by one visible position and project only supervised rows."""
        self.model._check_ids(input_ids)
        if labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device:
            raise ValueError("Expected aligned unshifted int64 labels")
        valid = _valid(input_ids, attention_mask)
        supervise = valid & (valid.long().cumsum(1) > 1) & (labels != -100)
        supervise &= input_ids < self.config.vocab_size
        if not supervise.any():
            raise ValueError("No valid answer targets")
        targets = labels[supervise]
        if ((targets < 0) | (targets >= self.config.vocab_size)).any():
            raise ValueError("Answers must contain ordinary language tokens")
        states = self.model(input_ids, attention_mask=attention_mask, **inputs)
        physical = torch.arange(input_ids.size(1), device=input_ids.device)
        predecessors = physical.masked_fill(~valid, -1).cummax(1).values
        rows, columns = supervise.nonzero(as_tuple=True)
        selected = states[rows, predecessors[rows, columns - 1]]
        if vocab_chunk_size is not None:
            return linear_cross_entropy(
                selected, self.lm_head.weight, targets, token_chunk_size=token_chunk_size,
                vocab_chunk_size=vocab_chunk_size,
            )
        return F.cross_entropy(self.lm_head(selected).float(), targets)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, *, compact_decode: bool = False, **inputs):
        """Return first-answer logits and optional text-only continuation storage.

        compact_decode applies only after the whole prompt has been processed.
        The returned snapshot supports decode, branch_logits and select.
        Keep the original visual memory if you want to prefill new questions.
        """
        if type(compact_decode) is not bool:
            raise ValueError("compact_decode must be a boolean")
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        logits = self.lm_head(result.last_hidden_state[rows, _last(cache.key_mask)])
        return logits, cache.compact_for_decode() if compact_decode else cache

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: MllamaCache, *, attention_mask: Tensor | None = None):
        """Advance text KV while retaining the exact same projected visual memory."""
        result = self.model.inspect(tokens, past_key_values=cache, attention_mask=attention_mask, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def branch_logits(
        self, tokens: Tensor, cache: MllamaCache, *, attention_mask: Tensor | None = None, tile_size: int = 128,
    ):
        """Compute answer distributions without materializing per-candidate KV copies."""
        if self.training:
            raise ValueError("Shared scoring requires eval mode")
        if (tokens.ndim != 3 or not tokens.numel() or tokens.dtype not in (torch.int32, torch.long)
                or tokens.device != self.embedding.weight.device):
            raise ValueError("Expected [batch, candidates, tokens] on the model device")
        self.model._check_snapshot(cache, len(tokens), model_revision(self.model))
        if ((tokens < 0) | (tokens >= self.config.vocab_size)).any():
            raise ValueError("Branch inputs must be text tokens")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.shape != tokens.shape or valid.device != tokens.device or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean mask matching candidate tokens")
        states = self.model.language_model.branches(tokens, valid, cache, tile_size)
        return self.lm_head(states)

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, max_new_tokens: int, *, temperature: float = 0.,
        top_k: int | None = None, top_p: float = 1., eos_token_id: int | list[int] | None = None,
        generator: torch.Generator | None = None, compact_decode: bool = False, **inputs,
    ):
        """Append text with an optional list of independent end-of-turn markers."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Use a nonnegative generation budget")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        stops = [] if eos is None else ([eos] if type(eos) is int else list(eos))
        if any(type(i) is not int or not 0 <= i < self.config.vocab_size for i in stops):
            raise ValueError("Use in-vocabulary end markers")
        modes = {layer: layer.training for layer in self.modules()}
        try:
            self.eval()
            logits, cache = self.prefill(input_ids, compact_decode=compact_decode, **inputs)
            # Avoid holding an input visual bank through the continuation loop.
            del inputs
            rows = [input_ids]
            done = torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
            stop_ids = input_ids.new_tensor(stops)
            for step in range(max_new_tokens):
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if stops:
                    token = token.masked_fill(done[:, None], stops[0])
                    done |= torch.isin(token[:, 0], stop_ids)
                rows.append(token)
                if step + 1 == max_new_tokens or (stops and done.all()):
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(rows, dim=1)
        finally:
            for layer, flag in modes.items():
                layer.training = flag
