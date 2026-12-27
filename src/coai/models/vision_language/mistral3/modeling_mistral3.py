"""Causal Mistral decoding over interleaved text and projected Pixtral patches.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral/modeling_mistral.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.branch_stream import _eos
from ....generation.multimodal import MultimodalCache
from ....generation.rotary_branches import RotaryBranchMixin
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ...language.mistral.modeling_mistral import MistralModel, next_token_loss
from ..paligemma.modeling_paligemma import _valid_keys
from .configuration_mistral3 import Mistral3Config
from .prefix_mistral3 import cached_inputs, prefix_rows
from .processing_mistral3 import image_sizes_for, image_spans
from .vision import Mistral3MultiModalProjector, PixtralVisionModel


class Mistral3ModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Mistral3CausalLMOutput(NamedTuple):
    logits: Tensor
    loss: Tensor | None
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class _Decoder(MistralModel):
    @property
    def owner(self):
        """Expose the native snapshot owner to CoAI's shared rotary branch reader."""
        return self._cache_owner


class _Mistral3PreTrainedModel(PreTrainedModel):
    config_class = Mistral3Config
    has_lm_head = False
    embedding_key = "model.language_model.embed_tokens.weight"

    @property
    def embedding(self):
        return self.language_model.embed_tokens

    def get_input_embeddings(self):
        return self.embedding

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Validate every named weight before materializing a single copy of the model."""
        state = dict(weights)
        if any(not isinstance(t, Tensor) or t.is_meta or not t.is_floating_point()
               or t.layout != torch.strided for t in state.values()):
            raise ValueError("Expected dense floating-point Mistral3 weights")
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            left, right = cls.embedding_key, "lm_head.weight"
            if left in state and right in state and not torch.equal(state[left], state[right]):
                raise ValueError("Tied input and output weights disagree")
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        decoder = model.language_model
        decoder.rotary_emb = decoder.rotary_class(config.text_config)
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        files = checkpoint_files(directory)
        state = read_weights(files)
        # Transformers 4.57.3 can export the pre-composition SafeTensors names.
        # Native model.pt always uses the literal module tree.
        if files[0].suffix != ".pt":
            mapping = {
                "language_model.model.": "model.language_model.",
                "language_model.lm_head.": "lm_head.",
                "vision_tower.": "model.vision_tower.",
                "multi_modal_projector.": "model.multi_modal_projector.",
            } if cls.has_lm_head else {"language_model.model.": "language_model."}
            for key in list(state):
                for old, new in mapping.items():
                    if key.startswith(old):
                        target = new + key[len(old):]
                        if target in state:
                            raise ValueError(f"Duplicate checkpoint weight {target}")
                        state[target] = state.pop(key)
                        break
            # SafeTensors omits the duplicate name for a tied matrix. Native
            # archives must carry both keys and always undergo strict loading.
            if cls.has_lm_head and config.tie_word_embeddings and cls.embedding_key in state:
                state.setdefault("lm_head.weight", state[cls.embedding_key])
        return cls.from_state_dict(config, state, device=device)

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


def _positions(ids, valid, previous, position_ids, cache_position):
    """Validate append-only physical slots and advance the rotary cursor by visible tokens."""
    if cache_position is not None:
        offset = 0 if previous is None else previous.length
        slots = torch.arange(offset, offset + ids.size(1), device=ids.device)
        if (cache_position.dtype not in (torch.int32, torch.long) or cache_position.device != ids.device
                or not torch.equal(cache_position, slots)):
            raise ValueError("cache_position must enumerate all new physical slots in order")
    if previous is None:
        if not valid.any(1).all():
            raise ValueError("Every prompt requires a visible token")
        keys = valid.clone()
        positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
        cursor = valid.sum(1)
    else:
        keys, positions, cursor = previous.extend(valid)
    if position_ids is not None:
        if (position_ids.shape not in (ids.shape, (1, ids.size(1))) or position_ids.device != ids.device
                or position_ids.dtype not in (torch.long, torch.int32)):
            raise ValueError("Expected integer position_ids for the current tokens")
        positions = position_ids.long().expand_as(ids)
        last = last_valid(valid)
        after = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1) + 1
        cursor = torch.where(last >= 0, after, cursor)
    return keys, positions, cursor


class Mistral3Model(_Mistral3PreTrainedModel):
    """Fuse patch features at IMG slots only. Break and end retain learned embeddings."""

    def __init__(self, config: Mistral3Config):
        super().__init__(config)
        self.vision_tower = PixtralVisionModel(
            config.vision_config, attention_backend=config.attention_backend,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.multi_modal_projector = Mistral3MultiModalProjector(config)
        self.language_model = _Decoder(config.text_config)

    def get_image_features(self, pixel_values, image_sizes, vision_feature_layer=None):
        """Return one [merged cells, decoder width] matrix per image, in prompt order."""
        if pixel_values is None:
            raise ValueError("Expected pixel_values for image projection")
        stride = self.config.image_stride
        sizes = image_sizes_for(self.config.vision_config, image_sizes, pixel_values,
                                stride=stride, device=self.embedding.weight.device)
        projected = self._project(pixel_values, sizes, vision_feature_layer)
        return projected.split([(h // stride) * (w // stride) for h, w in sizes])

    def _project(self, pixel_values, sizes, vision_feature_layer):
        config = self.config
        layer = config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        count = config.vision_config.num_hidden_layers + 1
        if type(layer) is not int or not -count <= layer < count:
            raise ValueError("Select a single Pixtral feature layer")
        final = layer in (-1, count - 1)
        output = self.vision_tower(pixel_values, sizes, output_hidden_states=not final)
        selected = output.last_hidden_state if final else output.hidden_states[layer]
        return self.multi_modal_projector(selected[0], sizes)

    def _fuse(self, ids, valid, pixel_values, image_sizes, image_hidden_states, vision_feature_layer):
        if (pixel_values is None) == (image_hidden_states is None):
            raise ValueError("Supply exactly one of pixel_values or projected image_hidden_states")
        sizes = image_sizes_for(self.config.vision_config, image_sizes, pixel_values,
                                stride=self.config.image_stride, device=ids.device)
        image_spans(self.config, ids, valid, sizes)
        features = image_hidden_states
        if pixel_values is not None:
            features = self._project(pixel_values, sizes, vision_feature_layer)
        stride = self.config.image_stride
        cells = sum((h // stride) * (w // stride) for h, w in sizes)
        if (not isinstance(features, Tensor) or not features.is_floating_point() or features.device != ids.device
                or features.shape != (cells, self.config.text_config.hidden_size)):
            raise ValueError("Expected projected image_hidden_states aligned with the merged grids")
        states = self.embedding(ids)
        markers = ids.eq(self.config.image_token_id)
        features = features.to(states.dtype)
        return states.masked_scatter(markers[..., None], features), features

    def inspect(self, input_ids: Tensor, **inputs) -> Mistral3ModelOutput:
        """Expose fused states, image projections, positions and optional decoder diagnostics."""
        return self._inspect(input_ids, append_media=False, **inputs)

    def _inspect(
        self, input_ids, *, append_media, pixel_values=None, image_sizes=None, image_hidden_states=None,
        attention_mask=None, position_ids=None, cache_position=None, past_key_values=None, use_cache=False,
        output_hidden_states=False, output_attentions=False, vision_feature_layer=None,
    ):
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.long, torch.int32)
                or input_ids.device != self.embedding.weight.device
                or ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("Expected in-vocabulary integer IDs [batch, time] on the model device")
        if past_key_values is not None and not isinstance(past_key_values, MultimodalCache):
            raise ValueError("Expected a MultimodalCache")
        valid = _valid_keys(input_ids, attention_mask, past_key_values)
        keys, positions, cursor = _positions(input_ids, valid, past_key_values, position_ids, cache_position)
        if vision_feature_layer is not None and pixel_values is None:
            raise ValueError("Selecting a vision feature layer requires pixel_values")
        has_images = pixel_values is not None or image_hidden_states is not None or image_sizes is not None
        if has_images:
            if past_key_values is not None and not append_media:
                raise ValueError("Cached continuation accepts text only")
            states, features = self._fuse(
                input_ids, valid, pixel_values, image_sizes, image_hidden_states, vision_feature_layer,
            )
        else:
            if torch.isin(input_ids, input_ids.new_tensor(self.config.media_ids)).any():
                raise ValueError("Expected text only without matching image data")
            states, features = self.embedding(input_ids), None
        # Let unpadded SDPA prefill use its implicit triangle without a T by T allocation.
        mask = None if past_key_values is None and attention_mask is None else keys
        output = self.language_model.inspect(
            inputs_embeds=states, attention_mask=mask, position_ids=positions,
            past_key_values=None if past_key_values is None else past_key_values.kv,
            use_cache=use_cache, output_hidden_states=output_hidden_states, output_attentions=output_attentions,
        )
        cache = MultimodalCache(output.past_key_values, keys, cursor) if use_cache else None
        return Mistral3ModelOutput(
            output.last_hidden_state, cache, positions, features, output.hidden_states, output.attentions,
        )

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class Mistral3ForImageTextToText(RotaryBranchMixin, _Mistral3PreTrainedModel):
    """Train a full image-text model and continue fused prompts with text-only KV updates."""

    has_lm_head = True

    def __init__(self, config: Mistral3Config):
        super().__init__(config)
        self.model = Mistral3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def vision_tower(self):
        return self.model.vision_tower

    @property
    def multi_modal_projector(self):
        return self.model.multi_modal_projector

    def get_output_embeddings(self):
        return self.lm_head

    def get_image_features(self, pixel_values, image_sizes, vision_feature_layer=None):
        return self.model.get_image_features(pixel_values, image_sizes, vision_feature_layer)

    def inspect(self, input_ids, *, labels=None, logits_to_keep=0, **inputs) -> Mistral3CausalLMOutput:
        """Expose logits and optional HF-style loss with -100 at all ignored positions."""
        if type(logits_to_keep) is not int or logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("Use a nonnegative logits suffix length and full logits for labels")
        result = self.model.inspect(input_ids, **inputs)
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None if labels is None else next_token_loss(logits, labels)
        return Mistral3CausalLMOutput(logits, loss, *result[1:])

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).logits

    def loss(self, input_ids, labels=None, *, attention_mask=None, vocab_chunk_size=None,
             token_chunk_size=256, **inputs):
        """Train on visible targets. Omitted labels supervise ordinary text after the first token."""
        states = self.model(input_ids, attention_mask=attention_mask, **inputs)
        valid = _valid_keys(input_ids, attention_mask)
        if labels is None:
            media = torch.isin(input_ids, input_ids.new_tensor(self.config.media_ids))
            labels = input_ids.long().masked_fill(media, -100)
        return shifted_loss(states, self.lm_head, labels, valid, vocab_chunk_size=vocab_chunk_size,
                            token_chunk_size=token_chunk_size)

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_rows(
            self.model, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt, block_size):
        return prefix_rows(self.model, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        return cached_inputs(self, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        """Append complete images only at validated prefix boundaries."""
        return self.model._inspect(**inputs, append_media=True, past_key_values=cache, use_cache=True)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(result.last_hidden_state[rows, last_valid(cache.key_mask)]), cache

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None, position_ids=None, cache_position=None):
        result = self.model.inspect(tokens, past_key_values=cache, use_cache=True, attention_mask=attention_mask,
                                    position_ids=position_ids, cache_position=cache_position)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    def _branch_phases(self, positions, config, dtype):
        # The common branch reader broadcasts a text coordinate over three axes.
        return self.language_model.rotary_emb(positions[0], dtype)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs):
        """Sample ordinary tokens, preserving the padded prompt and each module's training mode."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation budget")
        if max_new_tokens == 0:
            return input_ids
        eos = _eos(self, eos_token_id)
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
                logits[:, list(self.config.media_ids)] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos:
                    token = token.masked_fill(done[:, None], eos[0])
                    done |= torch.isin(token[:, 0], token.new_tensor(eos))
                parts.append(token)
                if step + 1 == max_new_tokens or (eos and done.all()):
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(parts, dim=1)
        finally:
            for module, training in modes.items():
                module.training = training
