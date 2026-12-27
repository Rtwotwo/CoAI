"""Native Qwen2.5-VL with a windowed vision tower and a causal Qwen2 decoder.

https://arxiv.org/abs/2502.13923
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....generation.multimodal import MultimodalCache
from ....generation.rotary_branches import RotaryBranchMixin
from ....generation.sampling import sample_next
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ...language.qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm
from ..paligemma.modeling_paligemma import _valid_keys
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, _initialize
from .configuration_qwen2_5_vl import Qwen2_5_VLConfig
from .position import mrope, positions_and_cursor
from .prefix_qwen2_5_vl import cached_inputs, prefix_rows
from .vision import Qwen2_5_VLVisionModel


class Qwen2_5_VLModelOutput(NamedTuple):
    """Physical cache, three logical axes and the cursor for the next text token."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    next_position: Tensor
    rope_deltas: Tensor


class Qwen2_5_VLPreTrainedModel(Qwen3VLPreTrainedModel):
    """Share native strict dense storage, tied aliases and sharding with Qwen3-VL."""

    config_class = Qwen2_5_VLConfig
    embedding_key = "model.language_model.embed_tokens.weight"

    @classmethod
    def canonicalize_checkpoint(cls, weights):
        """Translate tensor or header keys without touching their payloads."""
        # Older Qwen archives keep the tower outside model and the decoder
        # immediately under model. Live 4.57.3 state dicts need no conversion.
        state = {}
        for name, tensor in weights.items():
            if cls.has_lm_head and name.startswith("visual."):
                name = "model." + name
            elif name.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
                base = "model." if cls.has_lm_head else ""
                name = base + "language_model." + name.removeprefix("model.")
            if name in state:
                raise ValueError(f"Conflicting checkpoint aliases for {name}")
            state[name] = tensor
        return state

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Use the same alias validation as the metadata-only preflight."""
        return super().from_state_dict(config, cls.canonicalize_checkpoint(weights), device=device)


class Qwen2_5_VLTextModel(nn.Module):
    """Use native biased QKV projections with one set of mRoPE phases per call."""

    def __init__(self, config):
        super().__init__()
        self.config = text = config.text_config
        decoder = text.decoder_config(config.attention_backend)
        self.embed_tokens = nn.Embedding(text.vocab_size, text.hidden_size, text.pad_token_id)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(decoder, i) for i in range(text.num_hidden_layers))
        self.norm = Qwen2RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.gradient_checkpointing = config.gradient_checkpointing
        self.backend = config.attention_backend
        self.owner = object()

    @staticmethod
    def _index_window(block, states, phases, prefix, mask):
        """Compute local attention while exposing every cacheable edge.

        Serving one request only needs the last window minus one keys.
        Building the prefix tree also needs intermediate keys, because a
        later request may fork before that final window. Reuse the decoder
        attention backend and pass only the tail visible to the first new
        query. The full stream is retained solely for tree insertion.
        """
        attention = block.self_attn
        query, key, value = attention.project(block.input_layernorm(states), phases)
        if prefix is not None:
            key = torch.cat((prefix["key"], key), 2)
            value = torch.cat((prefix["value"], value), 2)
        start = max(0, key.size(2) - query.size(2) - attention.window + 1)
        result = attention._read(
            query, key[:, :, start:], value[:, :, start:], offset=0, prefix=None,
            attention_mask=mask, use_cache=False, output_attentions=False,
        )
        residual = states + result.states
        update = block.mlp(block.post_attention_layernorm(residual))
        return residual + update, {"key": key, "value": value}

    def forward(self, states, positions, visible, previous, use_cache, *, index_prefix=False):
        if previous is not None and (previous.owner is not self.owner or previous.batch_size != len(states)
                                     or len(previous.layers) != len(self.layers)):
            raise ValueError("Cache belongs to a different decoder or batch")
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (use_cache or previous is not None):
            raise ValueError("Activation checkpointing requires cache-free training")
        offset = previous.length if previous else 0
        mask = None if self.backend == "sdpa" and visible.all() else visible
        phases = mrope(positions, self.config, states.dtype)
        layers = []
        for i, block in enumerate(self.layers):
            options = dict(offset=offset, prefix=previous.layers[i] if previous else None,
                           attention_mask=mask, use_cache=use_cache, output_attentions=False)
            if index_prefix and block.self_attn.window is not None:
                states, kv = self._index_window(block, states, phases, options["prefix"], mask)
            elif recompute:
                states, kv, _, _ = checkpoint(block, states, phases, use_reentrant=False, **options)
            else:
                states, kv, _, _ = block(states, phases, **options)
            if use_cache:
                layers.append(kv)
        cache = DecoderCache(self.owner, visible.size(1), len(states), tuple(layers)) if use_cache else None
        return self.norm(states), cache


class Qwen2_5_VLModel(Qwen2_5_VLPreTrainedModel):
    """Replace visual placeholders with merged embeddings and decode the fused prompt."""

    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)
        self.visual = Qwen2_5_VLVisionModel(
            config.vision_config, backend=config.attention_backend, checkpointing=config.gradient_checkpointing,
        )
        self.language_model = Qwen2_5_VLTextModel(config)
        self.visual.apply(lambda module: _initialize(module, config.vision_config.initializer_range))
        self.language_model.apply(lambda module: _initialize(module, config.text_config.initializer_range))

    def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None,
                       second_per_grid_ts=None, attention_mask=None, *, seconds_per_grid_ts=None):
        """Return three position axes and offsets relative to padded prompt width."""
        positions, cursor = positions_and_cursor(
            self.config, input_ids, _valid_keys(input_ids, attention_mask), image_grid_thw, video_grid_thw,
            second_per_grid_ts, seconds_per_grid_ts,
        )
        return positions, cursor[:, None] - input_ids.size(1)

    def inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        pixel_values: Tensor | None = None, image_grid_thw: Tensor | None = None,
        pixel_values_videos: Tensor | None = None, video_grid_thw: Tensor | None = None,
        second_per_grid_ts=None, seconds_per_grid_ts=None,
        past_key_values: MultimodalCache | None = None, use_cache: bool = False,
    ) -> Qwen2_5_VLModelOutput:
        """Inspect a complete multimodal prompt or continue a cache with text alone."""
        return self._inspect(
            input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts, seconds_per_grid_ts=seconds_per_grid_ts,
            past_key_values=past_key_values, use_cache=use_cache, index_prefix=False,
        )

    def _inspect(
        self, input_ids: Tensor, *, attention_mask=None, pixel_values=None, image_grid_thw=None,
        pixel_values_videos=None, video_grid_thw=None, second_per_grid_ts=None, seconds_per_grid_ts=None,
        image_features=None, video_features=None, past_key_values, use_cache, index_prefix,
    ) -> Qwen2_5_VLModelOutput:
        """Accept projected media only through the validated prefix planner."""
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.int32, torch.long)
                or input_ids.device != self.embedding.weight.device):
            raise ValueError("Expected nonempty integer input IDs [batch, time] on the model device")
        if past_key_values is not None and not isinstance(past_key_values, MultimodalCache):
            raise TypeError("Expected a multimodal snapshot with positions and padding")
        valid = _valid_keys(input_ids, attention_mask, past_key_values)
        cfg = self.config
        media = ((cfg.image_token_id, pixel_values, image_grid_thw, image_features),
                 (cfg.video_token_id, pixel_values_videos, video_grid_thw, video_features))
        states = self.embedding(input_ids)
        if past_key_values is None or index_prefix:
            for _, pixels, grid, projected in media:
                if pixels is not None and projected is not None:
                    raise ValueError("Cannot combine raw and projected inputs for one modality")
                if (pixels is None and projected is None) != (grid is None):
                    raise ValueError("Provide packed pixels and their grid together")
            positions, cursor = positions_and_cursor(
                cfg, input_ids, valid, image_grid_thw, video_grid_thw, second_per_grid_ts, seconds_per_grid_ts,
            )
            for symbol, pixels, grid, projected in media:
                if grid is None:
                    continue
                features = self.visual(pixels, grid) if projected is None else projected
                slots = (valid & input_ids.eq(symbol)).flatten().nonzero(as_tuple=True)[0]
                if (features.shape != (len(slots), states.size(-1)) or not features.is_floating_point()
                        or features.device != states.device):
                    raise ValueError("Visual features must align with all valid media slots")
                states = states.flatten(0, 1).index_copy(0, slots, features.to(states.dtype)).view_as(states)

            visible, previous = valid, None
            if past_key_values is not None:
                # A complete media boundary leaves the axes on the text
                # diagonal. Offset the suffix by that coordinate, never by
                # the number of preceding physical tokens or patch cells.
                origin = past_key_values.next_position
                positions = (positions + origin[None, :, None]).masked_fill(~valid[None], 1)
                cursor = cursor + origin
                visible = torch.cat((past_key_values.key_mask, valid), 1)
                previous = past_key_values.kv
        else:
            if any(x is not None for x in (pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw,
                                           second_per_grid_ts, seconds_per_grid_ts)):
                raise ValueError("Supply media and timestamps during prefill only")
            if (torch.isin(input_ids, input_ids.new_tensor(cfg.media_ids)) & valid).any():
                raise ValueError("Only text may follow a cached prompt")
            visible, linear, cursor = past_key_values.extend(valid)
            positions = linear.unsqueeze(0).expand(3, -1, -1)
            previous = past_key_values.kv

        hidden, kv = self.language_model(states, positions, visible, previous, use_cache, index_prefix=index_prefix)
        snapshot = MultimodalCache(kv, visible.clone(), cursor.clone()) if use_cache else None
        return Qwen2_5_VLModelOutput(hidden, snapshot, positions, cursor, cursor[:, None] - visible.size(1))

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class Qwen2_5_VLForConditionalGeneration(RotaryBranchMixin, Qwen2_5_VLPreTrainedModel):
    """Train and generate text conditioned on images, video or language alone."""

    has_lm_head = True
    _branch_phases = staticmethod(mrope)

    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)
        self.model = Qwen2_5_VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            _initialize(self.lm_head, config.text_config.initializer_range)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        """Return vocabulary logits at all physical positions."""
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(self, input_ids, labels=None, *, attention_mask=None, vocab_chunk_size=None,
             token_chunk_size=256, **inputs):
        """Predict unshifted text labels from preceding visible states, ignoring -100 and media."""
        valid = _valid_keys(input_ids, attention_mask)
        labels = input_ids.long() if labels is None else labels
        if labels.shape != input_ids.shape or labels.device != input_ids.device or labels.dtype != torch.long:
            raise ValueError("Expected aligned int64 labels")
        reserved = input_ids.new_tensor(self.config.media_ids)
        targets = labels.masked_fill(torch.isin(input_ids, reserved) | torch.isin(labels, reserved), -100)
        hidden = self.model(input_ids, attention_mask=valid, **inputs)
        return shifted_loss(hidden, self.lm_head, targets, valid, vocab_chunk_size=vocab_chunk_size,
                            token_chunk_size=token_chunk_size)

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_rows(
            self.model, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt, block_size):
        """Keep each video and its effective interval in one contextual KV edge."""
        return prefix_rows(self.model, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        """Project missed temporal groups and restore clip order for the decoder."""
        return cached_inputs(self.model.visual, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        """Extend a tree path only at a validated boundary between whole items."""
        return self.model._inspect(**inputs, past_key_values=cache, use_cache=True, index_prefix=True)

    def restore_prefix(self, snapshot, revision):
        """Issue the bounded window of each local layer after restoring row padding."""
        decoder = self.model.language_model
        if "sliding_attention" not in decoder.config.layer_types:
            return snapshot
        layers = []
        for block, layer in zip(decoder.layers, snapshot.kv.layers, strict=True):
            attention = block.self_attn
            if attention.window is not None:
                layer = attention._snapshot(layer["key"], layer["value"])
            layers.append(layer)
        kv = DecoderCache(decoder.owner, snapshot.length, len(snapshot.key_mask), tuple(layers))
        return MultimodalCache(kv, snapshot.key_mask, snapshot.next_position)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, **inputs) -> tuple[Tensor, MultimodalCache]:
        """Project only each row's last visible prompt state and retain the decoder KV."""
        result = self.model.inspect(input_ids, **inputs, use_cache=True)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(result.last_hidden_state[rows, last_valid(cache.key_mask)]), cache

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: MultimodalCache, *, attention_mask=None):
        """Consume a text suffix and return logits and a new independently selectable snapshot."""
        result = self.model.inspect(tokens, past_key_values=cache, attention_mask=attention_mask, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs) -> Tensor:
        """Preserve the input rectangle and append only sampled text tokens."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation budget")
        if max_new_tokens == 0:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and (type(eos) is not int or eos not in range(self.config.vocab_size)
                                or eos in self.config.media_ids):
            raise ValueError("EOS must be a text token")
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                scores, cache = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Prefix cache belongs to a different model")
                result = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                scores, cache = result.logits, result.cache
            done = torch.zeros(len(input_ids), device=input_ids.device, dtype=torch.bool)
            output = [input_ids]
            for step in range(max_new_tokens):
                scores[:, list(self.config.media_ids)] = -torch.inf
                token = sample_next(scores, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos is not None:
                    token = token.masked_fill(done[:, None], eos)
                    done |= token[:, 0].eq(eos)
                output.append(token)
                if step + 1 == max_new_tokens or (eos is not None and done.all()):
                    break
                logits, cache = self.decode(token, cache)
                scores = logits[:, -1]
            return torch.cat(output, dim=1)
        finally:
            for module, mode in modes:
                module.training = mode
