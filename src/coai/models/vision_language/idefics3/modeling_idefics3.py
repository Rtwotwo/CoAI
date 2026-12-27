"""Interleave Idefics3 image blocks with causal Llama token embeddings.

https://arxiv.org/abs/2408.12637
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.branches import BranchPrefill, branch_context
from ....generation.multimodal import MultimodalCache
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import shared_prefix_attention
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ...language.llama import LlamaModel
from ..paligemma.modeling_paligemma import _valid_keys
from .configuration_idefics3 import Idefics3Config
from .prefix_idefics3 import cached_inputs, prefix_rows
from .vision import Idefics3Connector, Idefics3VisionTransformer


class Idefics3ModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Idefics3PreTrainedModel(PreTrainedModel):
    """Preserve upstream names for both native and SafeTensors archives."""

    config_class = Idefics3Config
    has_lm_head = False
    embedding_key = "model.text_model.embed_tokens.weight"

    @property
    def embedding(self):
        base = self.model if self.has_lm_head else self
        return base.text_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        state = dict(weights)
        if any(not isinstance(x, Tensor) or x.is_meta or not x.is_floating_point() for x in state.values()):
            raise ValueError("Expected dense floating-point weights")
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            embed, head = state.get(cls.embedding_key), state.get("lm_head.weight")
            if embed is None and head is None:
                raise ValueError("Missing shared token embeddings")
            if embed is not None and head is not None and not torch.equal(embed, head):
                raise ValueError("Inconsistent shared token embeddings")
            state[cls.embedding_key] = state["lm_head.weight"] = embed if embed is not None else head
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        base = model.model if cls.has_lm_head else model
        # Rotary frequencies are derived, nonpersistent buffers on the meta model.
        base.text_model.rotary_emb = base.text_model.rotary_class(config.text_config)
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu", position_bucket_policy=None):
        """Use the archive policy by default. An explicit policy creates a fresh model."""
        config = cls.config_class.from_pretrained(directory)
        if position_bucket_policy is not None:
            config = config.with_position_policy(position_bucket_policy)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory)), device=device)

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class Idefics3Model(Idefics3PreTrainedModel):
    """Run vision once during prefill and cache only the fused causal sequence."""

    def __init__(self, config: Idefics3Config):
        super().__init__(config)
        self.vision_model = Idefics3VisionTransformer(
            config.vision_config, attention_backend=config.attention_backend,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.connector = Idefics3Connector(config)
        self.text_model = LlamaModel(config.text_config)
        self.image_seq_len = config.image_seq_len
        self.image_token_id = config.image_token_id

    def _encode_images(self, pixels, mask, marker_counts=None):
        vision = self.config.vision_config
        patch = vision.patch_size
        if (pixels.ndim != 5 or not pixels.is_floating_point() or pixels.device != self.embedding.weight.device
                or pixels.size(2) != vision.num_channels or not pixels.numel()):
            raise ValueError("Expected normalized pixels [batch, images, channels, height, width]")
        batch, count, _, height, width = pixels.shape
        tokens = self.config.image_tokens_for_size(height, width)
        pixels = pixels.to(self.vision_model.embeddings.patch_embedding.weight.dtype)
        real = pixels.ne(0).any(dim=(2, 3, 4))
        if marker_counts is not None and (
            batch != len(marker_counts) or not torch.equal(real.sum(1) * tokens, marker_counts)
        ):
            raise ValueError("Image marker counts must match nonzero images in each row")
        packed = pixels[real]
        visible = None
        if mask is not None:
            if (mask.shape != (batch, count, height, width) or mask.device != pixels.device
                    or not ((mask == 0) | (mask == 1)).all()):
                raise ValueError("Expected a binary pixel_attention_mask [batch, images, height, width]")
            windows = mask[real].unfold(1, patch, patch).unfold(2, patch, patch)
            visible = windows.bool().any(dim=(-2, -1))
        if not len(packed):
            return pixels.new_empty((0, tokens, self.config.text_config.hidden_size))
        return self.connector(self.vision_model(packed, visible).last_hidden_state)

    def get_image_features(self, pixel_values: Tensor, pixel_attention_mask: Tensor | None = None) -> Tensor:
        """Return projected real images in batch-major, then image-slot order."""
        return self._encode_images(pixel_values, pixel_attention_mask)

    def inspect(
        self, input_ids: Tensor, *, pixel_values: Tensor | None = None,
        pixel_attention_mask: Tensor | None = None, image_hidden_states: Tensor | None = None,
        attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
        past_key_values: MultimodalCache | None = None, use_cache: bool = False,
        output_hidden_states: bool = False, output_attentions: bool = False,
    ) -> Idefics3ModelOutput:
        """Return fused states, packed features and optional request-local snapshots."""
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.long, torch.int32)
                or input_ids.device != self.embedding.weight.device
                or ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("Expected in-vocabulary integer IDs [batch, time] on the model device")
        if past_key_values is not None and not isinstance(past_key_values, MultimodalCache):
            raise ValueError("Expected a multimodal cache")
        valid = _valid_keys(input_ids, attention_mask, past_key_values)
        markers = input_ids == self.image_token_id
        if (markers & ~valid).any():
            raise ValueError("Image markers cannot occupy masked slots")
        if pixel_values is None and pixel_attention_mask is not None:
            raise ValueError("pixel_attention_mask requires pixel_values")
        features = image_hidden_states
        if past_key_values is not None:
            if pixel_values is not None or features is not None or markers.any():
                raise ValueError("Cached continuation accepts text only")
            keys, positions, cursor = past_key_values.extend(valid)
        else:
            if not valid.any(1).all():
                raise ValueError("Every prompt needs at least one visible token")
            keys = valid.clone()
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            cursor = valid.sum(1)
            counts = markers.sum(1)
            if pixel_values is not None:
                if features is not None:
                    raise ValueError("Choose pixel_values or image_hidden_states")
                features = self._encode_images(pixel_values, pixel_attention_mask, counts)
            elif features is not None:
                if (features.ndim != 3 or features.size(2) != self.config.text_config.hidden_size
                        or not features.is_floating_point() or features.device != input_ids.device
                        or not features.size(1) or (counts % features.size(1)).any()
                        or counts.sum() != features.size(0) * features.size(1)):
                    raise ValueError("Expected packed projected image blocks aligned with each row")
            elif markers.any():
                raise ValueError("Image markers require pixels or projected image features")

        if position_ids is not None:
            if (position_ids.shape not in ((1, input_ids.size(1)), input_ids.shape)
                    or position_ids.device != input_ids.device or position_ids.dtype not in (torch.long, torch.int32)):
                raise ValueError("Expected integer position IDs for the current tokens")
            positions = position_ids.long().expand_as(input_ids)
            last = last_valid(valid)
            next_ids = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1) + 1
            cursor = torch.where(last >= 0, next_ids, cursor)
        states = self.embedding(input_ids)
        if features is not None:
            states = states.masked_scatter(markers[..., None], features.to(states.dtype))
        output = self.text_model.inspect(
            inputs_embeds=states, attention_mask=keys, position_ids=positions,
            past_key_values=None if past_key_values is None else past_key_values.kv,
            use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        cache = MultimodalCache(output.past_key_values, keys, cursor) if use_cache else None
        return Idefics3ModelOutput(
            output.last_hidden_state, cache, positions, features, output.hidden_states, output.attentions,
        )

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class Idefics3ForConditionalGeneration(Idefics3PreTrainedModel):
    """Causal teacher forcing and branchable text decoding from visual prompts."""

    has_lm_head = True

    def __init__(self, config: Idefics3Config):
        super().__init__(config)
        self.model = Idefics3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    def get_image_features(self, pixel_values, pixel_attention_mask=None):
        return self.model.get_image_features(pixel_values, pixel_attention_mask)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(self, input_ids, labels, *, attention_mask=None, vocab_chunk_size=None,
             token_chunk_size=256, **inputs):
        """Use unshifted labels with -100 for unsupervised prompt and image positions."""
        states = self.model(input_ids, attention_mask=attention_mask, **inputs)
        return shifted_loss(states, self.lm_head, labels, _valid_keys(input_ids, attention_mask),
                            vocab_chunk_size=vocab_chunk_size, token_chunk_size=token_chunk_size)

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_rows(
            self.model, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt: dict[str, Tensor], block_size: int):
        """Choose complete text and image boundaries before prefix lookup."""
        return prefix_rows(self.model, prompt, block_size)

    def plan_staged_prefix(self, prompt, block_size: int, staging_bytes: int):
        """Fingerprint groups of adjacent frames without changing prompt boundaries."""
        return prefix_rows(self.model, prompt, block_size, staging_bytes=staging_bytes)

    def cached_suffix(self, row, matched, features, namespace):
        """Resolve independent image projections for the unmatched blocks."""
        return cached_inputs(self, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache: MultimodalCache | None):
        """Append a planned, unpadded suffix, possibly including new images."""
        if cache is None or ("pixel_values" not in inputs and "image_hidden_states" not in inputs):
            return self.model.inspect(**inputs, past_key_values=cache, use_cache=True)

        # Only a validated prefix boundary permits appending image blocks.
        # Ordinary cached decoding continues to accept text exclusively.
        ids = inputs["input_ids"]
        features = inputs.get("image_hidden_states")
        if features is None:
            features = self.get_image_features(inputs["pixel_values"], inputs.get("pixel_attention_mask"))
        states = self.embedding(ids)
        markers = ids == self.config.image_token_id
        states = states.masked_scatter(markers[..., None], features.to(states.dtype))
        keys, positions, cursor = cache.extend(torch.ones_like(ids, dtype=torch.bool))
        output = self.model.text_model.inspect(
            inputs_embeds=states, attention_mask=keys, position_ids=positions,
            past_key_values=cache.kv, use_cache=True,
        )
        snapshot = MultimodalCache(output.past_key_values, keys, cursor)
        return Idefics3ModelOutput(
            output.last_hidden_state, snapshot, positions, features, output.hidden_states, output.attentions,
        )

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(result.last_hidden_state[rows, last_valid(cache.key_mask)]), cache

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None):
        result = self.model.inspect(tokens, past_key_values=cache, attention_mask=attention_mask, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def branch_logits(self, tokens, cache, *, attention_mask=None, tile_size=128):
        """Read a single fused prompt when scoring multiple continuations."""
        return self._branches(tokens, cache, attention_mask, tile_size, retain=False)

    @torch.no_grad()
    def branch_prefill(self, tokens, cache, *, attention_mask=None, tile_size=128):
        """Retain branch-local Llama projections for later text decoding."""
        return self._branches(tokens, cache, attention_mask, tile_size, retain=True)

    def _branches(self, tokens, cache, attention_mask, tile_size, *, retain, past=None):
        # Share the normalized attention denominator across prompt and
        # private partitions as in https://arxiv.org/abs/2402.05099.
        if self.training or not isinstance(cache, MultimodalCache):
            raise ValueError("Use eval mode and an Idefics3 prompt cache")
        if (tokens.ndim != 3 or not tokens.numel() or tokens.device != self.embedding.weight.device
                or tokens.dtype not in (torch.int32, torch.long)
                or ((tokens < 0) | (tokens >= self.config.vocab_size)
                    | (tokens == self.config.image_token_id)).any()):
            raise ValueError("Expected ordinary text IDs [batch, branches, time]")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.dtype != torch.bool or valid.device != tokens.device or valid.shape != tokens.shape:
            raise ValueError("Invalid candidate mask")
        decoder = self.model.text_model
        batch, choices, _ = tokens.shape
        decoder._offset(batch, cache.kv)
        origin, histories = branch_context(cache, valid, past)
        positions = origin + valid.long().cumsum(-1) - 1
        states = self.embedding(tokens.flatten(0, 1))
        phases = decoder.rotary_emb(positions.masked_fill(~valid, 1).flatten(0, 1), states.dtype)
        layers, limits = [], []
        for block, history in zip(decoder.layers, histories, strict=True):
            attention = block.self_attn
            q, k, v = attention.project(block.input_layernorm(states), phases)
            if retain:
                layers.append(dict(key=k, value=v))
                limits.append(None if attention.window is None else attention.window - 1)
            context = shared_prefix_attention(
                *(x.unflatten(0, (batch, choices)) for x in (q, k, v)),
                history["key"], history["value"], suffix_mask=valid, private=history.get("private"),
                prefix_mask=cache.key_mask[:, cache.length - history["key"].size(2):],
                scale=attention.scaling, window=attention.window, window_prefix=True,
                tile_size=tile_size,
            )
            states = states + attention.o_proj(context.flatten(0, 1).transpose(1, 2).flatten(2))
            states = states + block.mlp(block.post_attention_layernorm(states))
        hidden = decoder.norm(states)
        if retain:
            return BranchPrefill.project(hidden, valid, self.lm_head, layers, limits)
        return self.lm_head(hidden).unflatten(0, (batch, choices))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs):
        """Append text without re-encoding images or sampling visual markers."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation budget")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        eos = [] if eos is None else eos if isinstance(eos, list) else [eos]
        if any(type(t) is not int or t not in range(self.config.vocab_size) or t in self.config.media_ids for t in eos):
            raise ValueError("Expected text EOS IDs")
        modes = {m: m.training for m in self.modules()}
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
            for step in range(max_new_tokens):
                logits[:, self.config.image_token_id] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos:
                    token = token.masked_fill(done[:, None], eos[0])
                    done |= torch.isin(token[:, 0], token.new_tensor(eos))
                parts.append(token)
                if step + 1 == max_new_tokens or done.all():
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(parts, 1)
        finally:
            for module, training in modes.items():
                module.training = training
