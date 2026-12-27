"""CLIP-to-Llama fusion and autoregressive text decoding for LLaVA 1.5.

https://arxiv.org/abs/2310.03744
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/modeling_llava.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.multimodal import MultimodalCache
from ....generation.rotary_branches import RotaryBranchMixin
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import tiled_causal_attention
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ...language.llama import LlamaAttention, LlamaDecoderLayer, LlamaMLP, LlamaModel, LlamaRMSNorm
from ...language.llama.modeling_llama import AttentionResult, decoder_mask
from . import prefix_llava
from .configuration_llava import LlavaConfig
from .vision import LlavaMultiModalProjector, LlavaVisionTower


class LlavaModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class LlavaCausalLMOutput(NamedTuple):
    logits: Tensor
    loss: Tensor | None
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class _PromptAttention(LlamaAttention):
    """Attend over the fused text and visual positions in physical slot order.

    Query tiling bounds the SDPA mask independently of CLIP microbatching.
    The complete attention map requested by diagnostics still uses the
    reference decoder. The eager padding convention is preserved below.

    https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py
    https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
    """

    query_chunk_size: int | None = None

    def _read(self, q, k, v, *, offset, prefix, attention_mask, use_cache, output_attentions):
        rows = q.size(2)
        tiled = self.query_chunk_size is not None and rows > self.query_chunk_size
        # Even without tiling a rectangular CUDA read can request the
        # lower-right bias directly, provided every retained key is live.
        rectangular = offset > 0 and rows > 1 and attention_mask is None and q.is_cuda
        if self.backend == "sdpa" and not output_attentions and (tiled or rectangular):
            # Append once, even when a tile boundary falls inside a visual span.
            # The cache retains grouped heads and the original projection dtypes.
            if offset:
                if prefix is None:
                    raise ValueError("Missing prefix at a nonzero decoder offset")
                k, v = self._append(k, v, prefix, offset)
            cache = self._snapshot(k, v) if use_cache else {}
            # Autocast can leave RoPE in FP32 and V in BF16 or FP16. Match
            # SDPA's input conversion without narrowing the saved keys.
            heads = tiled_causal_attention(
                q.to(v.dtype), k.to(v.dtype), v, tile_size=self.query_chunk_size or rows,
                key_mask=None if attention_mask is None else attention_mask.bool(),
                scale=self.scaling, dropout_p=self.dropout if self.training else 0.,
            )
            return AttentionResult(self.o_proj(heads.transpose(1, 2).flatten(2)), cache, None)
        if offset or attention_mask is None or self.backend != "eager":
            return super()._read(
                q, k, v, offset=offset, prefix=prefix, attention_mask=attention_mask,
                use_cache=use_cache, output_attentions=output_attentions,
            )
        # In Transformers eager mode a fully masked query has uniform probabilities.
        # Those slots stay invisible as keys in the current and every later pass.
        cache = self._snapshot(k, v) if use_cache else {}
        visible = decoder_mask(q.size(2), k.size(2), q.device, None, attention_mask)
        bias = q.new_zeros(visible.shape).masked_fill_(~visible, torch.finfo(q.dtype).min)
        score = (q @ k.repeat_interleave(self.groups, 1).transpose(-2, -1)) * self.scaling
        weights = (score + bias).softmax(-1, dtype=torch.float32).to(q.dtype)
        weights = nn.functional.dropout(weights, self.dropout, self.training)
        output = weights @ v.repeat_interleave(self.groups, 1)
        states = self.o_proj(output.transpose(1, 2).flatten(2))
        return AttentionResult(states, cache, weights if output_attentions else None)


class _LanguageLayer(LlamaDecoderLayer):
    def __init__(self, config, index):
        nn.Module.__init__(self)
        self.self_attn = _PromptAttention(config, index)
        self.input_layernorm = LlamaRMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.dim, config.rms_norm_eps)
        self.mlp = LlamaMLP(config)


class _LanguageModel(LlamaModel):
    layer_class = _LanguageLayer

    def decoder_key_mask(self, keys: Tensor, query_length: int) -> Tensor | None:
        """Elide redundant SDPA masks while preserving the caller's KV metadata.

        Check the entire physical history once per multi-token forward.
        A fully valid suffix can still follow padding. Keep the original
        per-key mask on single-token calls to avoid an extra device sync.
        """
        if self.config.attention_backend == "sdpa" and query_length > 1 and keys.all():
            return None
        return keys

    @property
    def owner(self):
        """Expose the decoder snapshot identity to RotaryBranchMixin."""
        return self._cache_owner


class _LlavaPreTrainedModel(PreTrainedModel):
    config_class = LlavaConfig
    has_lm_head = False

    @property
    def embedding(self):
        base = self.model if self.has_lm_head else self
        return base.language_model.embed_tokens

    def get_input_embeddings(self):
        return self.embedding

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Strictly load current or original HF key names without a second weight allocation."""
        state = {}
        root = "model." if cls.has_lm_head else ""
        aliases = {
            "language_model.model.": root + "language_model.",
            "language_model.lm_head.": "lm_head.",
            "vision_tower.": root + "vision_tower.",
            "multi_modal_projector.": root + "multi_modal_projector.",
        }
        for name, tensor in weights.items():
            if not isinstance(tensor, Tensor) or not tensor.is_floating_point() or tensor.is_meta:
                raise ValueError("Expected materialized floating-point weights")
            for old, new in aliases.items():
                if name.startswith(old):
                    name = new + name[len(old):]
                    break
            if name in state:
                raise ValueError(f"Duplicate checkpoint key after conversion: {name}")
            state[name] = tensor
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            key = "model.language_model.embed_tokens.weight"
            table, head = state.get(key), state.get("lm_head.weight")
            if table is None and head is None:
                raise ValueError("Missing shared token embeddings")
            if table is not None and head is not None and not torch.equal(table, head):
                raise ValueError("Inconsistent tied weights")
            state[key] = state["lm_head.weight"] = table if table is not None else head
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        decoder = model.model.language_model if cls.has_lm_head else model.language_model
        decoder.rotary_emb = decoder.rotary_class(config.text_config)
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory)), device=device)

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


def _visibility(ids, mask, cache):
    """Accept a suffix mask or a full mask that preserves the cached visibility."""
    if mask is None:
        return torch.ones_like(ids, dtype=torch.bool)
    if mask.device != ids.device or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected a binary mask on the input device")
    if cache is not None and mask.shape == (len(ids), cache.length + ids.size(1)):
        if not torch.equal(mask[:, :cache.length].bool(), cache.key_mask):
            raise ValueError("A suffix cannot change the cached key mask")
        mask = mask[:, cache.length:]
    if mask.shape != ids.shape:
        raise ValueError("Mask must cover the current tokens or the entire key history")
    return mask.bool()


class LlavaModel(_LlavaPreTrainedModel):
    """Fuse ordered image blocks into the text sequence before causal attention."""

    def __init__(self, config: LlavaConfig):
        super().__init__(config)
        self.vision_tower = LlavaVisionTower(config)
        self.multi_modal_projector = LlavaMultiModalProjector(config)
        self.language_model = _LanguageModel(config.text_config)
        for layer in self.language_model.layers:
            layer.self_attn.query_chunk_size = config.text_query_chunk_size

    def _check_pixels(self, pixels, *, device=None):
        if device is None:
            device = self.embedding.weight.device
        v = self.config.vision_config
        if (not isinstance(pixels, Tensor) or pixels.ndim != 4 or not pixels.numel()
                or pixels.shape[1:] != (v.num_channels, v.image_size, v.image_size)
                or not pixels.is_floating_point() or pixels.device != device):
            raise ValueError("Expected normalized [images, channels, side, side] CLIP pixels on the model device")

    def get_image_features(self, pixel_values: Tensor) -> Tensor:
        """Return [images, features per image, text width] before text fusion."""
        self._check_pixels(pixel_values)
        return self.multi_modal_projector(self.vision_tower(pixel_values))

    def validate_media(self, ids, valid, pixels, features, *, device=None):
        """Enforce complete image runs per row, including adjacent image blocks."""
        if pixels is not None and features is not None:
            raise ValueError("Choose pixel_values or image_hidden_states")
        marker = ids == self.config.image_token_id
        width = self.config.image_seq_length
        if (marker & ~valid).any():
            raise ValueError("Image markers cannot be masked")
        if pixels is not None:
            self._check_pixels(pixels, device=device)
            count = len(pixels)
        elif features is not None:
            if (features.ndim != 3 or features.shape[1:] != (width, self.config.text_config.hidden_size)
                    or not features.numel() or not features.is_floating_point()
                    or features.device != self.embedding.weight.device):
                raise ValueError("Invalid projected image blocks")
            count = len(features)
        else:
            count = 0
        if marker.sum() != count * width:
            raise ValueError("Image marker count does not match the supplied images")
        if count:
            # At every run boundary the row's cumulative count must be divisible by width.
            ends = marker.clone()
            ends[:, :-1] &= ~marker[:, 1:]
            if (marker.long().cumsum(1)[ends] % width).any():
                raise ValueError("Each image requires a contiguous marker block within one row")
        return marker

    def inspect(
        self, input_ids: Tensor, pixel_values: Tensor | None = None, *, attention_mask=None,
        position_ids=None, image_hidden_states=None, past_key_values: MultimodalCache | None = None,
        use_cache=False, output_attentions=False, output_hidden_states=False, cache_position=None,
        _planned_suffix=False,
    ) -> LlavaModelOutput:
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.long, torch.int32)
                or input_ids.device != self.embedding.weight.device
                or ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("Expected in-vocabulary integer IDs [batch, time] on the model device")
        past = past_key_values
        if past is not None:
            if not isinstance(past, MultimodalCache):
                raise ValueError("Expected a multimodal cache")
            self.language_model._offset(len(input_ids), past.kv)
            if not _planned_suffix and (pixel_values is not None or image_hidden_states is not None
                                        or (input_ids == self.config.image_token_id).any()):
                raise ValueError("Cached decoding accepts text only")
        if cache_position is not None:
            start = 0 if past is None else past.length
            slots = torch.arange(start, start + input_ids.size(1), device=input_ids.device)
            if cache_position.dtype not in (torch.int32, torch.long) or not torch.equal(cache_position, slots):
                raise ValueError("cache_position must enumerate physical suffix slots")
        valid = _visibility(input_ids, attention_mask, past)
        if past is None:
            if not valid.any(1).all():
                raise ValueError("Each prompt needs a visible token")
            keys = valid.clone()
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            cursor = valid.sum(1)
        else:
            keys, positions, cursor = past.extend(valid)
        if position_ids is not None:
            if (position_ids.shape not in (input_ids.shape, (1, input_ids.size(1)))
                    or position_ids.dtype not in (torch.int32, torch.long) or position_ids.device != input_ids.device):
                raise ValueError("Expected integer position IDs aligned with the current tokens")
            positions = position_ids.long().expand_as(input_ids)
            last = last_valid(valid)
            end = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
            cursor = torch.where(last >= 0, end + 1, cursor)
        markers = self.validate_media(input_ids, valid, pixel_values, image_hidden_states)
        features = self.get_image_features(pixel_values) if pixel_values is not None else image_hidden_states
        states = self.embedding(input_ids)
        if features is not None:
            states = states.masked_scatter(markers[..., None], features.to(states.dtype))
        result = self.language_model.inspect(
            inputs_embeds=states, position_ids=positions,
            attention_mask=self.language_model.decoder_key_mask(keys, input_ids.size(1)),
            past_key_values=None if past is None else past.kv, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        cache = MultimodalCache(result.past_key_values, keys, cursor) if use_cache else None
        return LlavaModelOutput(
            result.last_hidden_state, cache, positions, features, result.hidden_states, result.attentions,
        )

    def forward(self, input_ids, pixel_values=None, **inputs):
        return self.inspect(input_ids, pixel_values, **inputs).last_hidden_state


class LlavaForConditionalGeneration(RotaryBranchMixin, _LlavaPreTrainedModel):
    """Train on interleaved visual prompts and reuse their KV for text continuations."""

    has_lm_head = True

    def __init__(self, config: LlavaConfig):
        super().__init__(config)
        self.model = LlavaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    @property
    def vision_tower(self):
        return self.model.vision_tower

    @property
    def multi_modal_projector(self):
        return self.model.multi_modal_projector

    @property
    def language_model(self):
        return self.model.language_model

    def get_output_embeddings(self):
        return self.lm_head

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values)

    def forward(self, input_ids, pixel_values=None, *, logits_to_keep=0, **inputs):
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        states = self.model(input_ids, pixel_values, **inputs)
        return self.lm_head(states[:, -logits_to_keep:])

    def _loss(self, states, ids, labels, mask, **options):
        if labels.shape != ids.shape or labels.device != ids.device or labels.dtype != torch.long:
            raise ValueError("Expected unshifted int64 labels aligned with the input")
        labels = labels.masked_fill(ids == self.config.image_token_id, -100)
        return shifted_loss(states, self.lm_head, labels, _visibility(ids, mask, None), **options)

    def loss(self, input_ids, labels, *, attention_mask=None, vocab_chunk_size=None,
             token_chunk_size=256, **inputs):
        """Project only supervised positions. Ignore padding, image targets and -100."""
        states = self.model(input_ids, attention_mask=attention_mask, **inputs)
        return self._loss(states, input_ids, labels, attention_mask, vocab_chunk_size=vocab_chunk_size,
                          token_chunk_size=token_chunk_size)

    def inspect(self, input_ids, pixel_values=None, *, labels=None, attention_mask=None,
                logits_to_keep=0, **inputs):
        """Return logits, optional loss, layer diagnostics, image features and KV."""
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None and (logits_to_keep or inputs.get("past_key_values") is not None):
            raise ValueError("Label loss requires a complete sequence")
        result = self.model.inspect(input_ids, pixel_values, attention_mask=attention_mask, **inputs)
        states = result.last_hidden_state
        loss = None if labels is None else self._loss(states, input_ids, labels, attention_mask)
        return LlavaCausalLMOutput(self.lm_head(states[:, -logits_to_keep:]), loss, *result[1:])

    def _branch_phases(self, positions, config, dtype):
        # LLaVA uses one ordinary Llama position axis for both text and images.
        return self.language_model.rotary_emb(positions[0], dtype)

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_llava.plan_prefix(
            self.model, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt, block_size):
        return prefix_llava.plan_prefix(self.model, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        return prefix_llava.cached_suffix(self.model, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        """Append a validated prompt suffix, which can contain new whole images."""
        return self.model.inspect(**inputs, past_key_values=cache, use_cache=True, _planned_suffix=True)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        """Return next-token logits at each row's last visible slot and its snapshot."""
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(result.last_hidden_state[rows, last_valid(cache.key_mask)]), cache

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None, position_ids=None, cache_position=None):
        """Append one or more text IDs without mutating the supplied snapshot."""
        result = self.model.inspect(tokens, past_key_values=cache, attention_mask=attention_mask,
                                    position_ids=position_ids, cache_position=cache_position, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs):
        """Append text to the original padded prompt while suppressing visual markers."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative token budget")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        stops = [] if eos is None else list(eos) if isinstance(eos, (tuple, list)) else [eos]
        if any(type(t) is not int or not 0 <= t < self.config.vocab_size or t in self.config.media_ids
               for t in stops):
            raise ValueError("Expected text EOS IDs")
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                logits, cache = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Prefix cache belongs to a different model")
                result = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                logits, cache = result.logits, result.cache
            parts = [input_ids]
            done = torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
            stop_ids = input_ids.new_tensor(stops)
            for step in range(max_new_tokens):
                logits[:, self.config.image_token_id] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if stops:
                    pad = self.config.pad_token_id
                    token = token.masked_fill(done[:, None], stops[0] if pad is None else pad)
                    done |= torch.isin(token[:, 0], stop_ids)
                parts.append(token)
                if step + 1 == max_new_tokens or stops and done.all():
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(parts, 1)
        finally:
            for module, training in modes:
                module.training = training
