"""Early fusion of Llama 4 tile sequences with the interleaved RoPE / NoPE decoder.

References
----------
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md

The published layout puts the LM head inside language_model. Keep this
structure for strict checkpoint loading and expose the same projection
through a property for the CoAI trainer and prefix store.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.multimodal import MultimodalCache
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ...language.llama4 import Llama4ForCausalLM, Llama4TextModel
from ..llava.modeling_llava import _visibility
from . import prefix_llama4_vl
from .configuration_llama4_vl import Llama4Config
from .vision import Llama4MultiModalProjector, Llama4VisionModel


class Llama4ModelOutput(NamedTuple):
    """Expose the tile encoder output and the actual vectors consumed by the LM.

    A projection-only cache hit has no unprojected image_hidden_states.
    Both representations retain the tile and patch dimensions.
    """

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    projected_image_features: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]


class Llama4ConditionalOutput(NamedTuple):
    """Language predictions together with the corresponding decoder snapshot."""

    logits: Tensor
    loss: Tensor | None
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    projected_image_features: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]


class Llama4Model(PreTrainedModel):
    """Tile encoder and sparse text backbone for Scout and Maverick.

    The prompt owns all separators. Only patch slots are replaced, in row,
    tile and then patch order. No request state is kept on the module.
    """

    config_class = Llama4Config
    has_lm_head = False

    def __init__(self, config: Llama4Config):
        super().__init__(config)
        self.vision_model = Llama4VisionModel(config.vision_config)
        self.multi_modal_projector = Llama4MultiModalProjector(config)
        decoder = Llama4ForCausalLM if self.has_lm_head else Llama4TextModel
        self.language_model = decoder(config.text_config)
        torch.nn.init.normal_(self.multi_modal_projector.linear_1.weight, std=config.text_config.initializer_range)

    @property
    def decoder(self):
        return self.language_model.model if self.has_lm_head else self.language_model

    @property
    def embedding(self):
        return self.decoder.embed_tokens

    def gradient_checkpointing_enable(self):
        """Recompute text blocks during training while retaining the visual gradient path."""
        self.decoder.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.decoder.gradient_checkpointing = False

    def get_input_embeddings(self):
        return self.embedding

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Assign packed experts in place without first allocating a random full-size model."""
        state = dict(weights)
        if any(not isinstance(p, Tensor) or p.is_meta or not p.is_floating_point() for p in state.values()):
            raise ValueError("Llama 4 expects materialized floating-point checkpoint tensors")
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            first = cls.embedding_key
            second = cls.lm_head_key
            if first not in state and second not in state:
                raise ValueError("Missing shared text embedding")
            if first in state and second in state and not torch.equal(state[first], state[second]):
                raise ValueError("Tied weights must agree")
            state[first] = state[second] = state.get(first, state.get(second))
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        # Nonpersistent rotary bands do not appear in the state dictionary.
        model.decoder.rotary_emb = model.decoder.rotary_class(config.text_config)
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        """Read a local single-file or indexed checkpoint with strict shape checks."""
        config = cls.config_class.from_pretrained(directory)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory)), device=device)

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)

    def get_image_features(self, pixel_values):
        """Return the unprojected tile features exposed by Transformers 4.57.3."""
        return self.vision_model(pixel_values)

    def get_projected_image_features(self, pixel_values):
        """Project each tile independently so other images and text cannot affect it."""
        return self.multi_modal_projector(self.vision_model(pixel_values))

    def validate_media(self, ids, valid, pixels, features, *, device=None):
        """Check tile boundaries before a lookup, including a possible complete cache hit.

        The count alone cannot detect two partial tiles on different rows.
        Inspect the coordinates of each group and reject holes in its patch
        run. Delimiters between runs use ordinary vocabulary embeddings.
        """
        if pixels is not None and features is not None:
            raise ValueError("Supply pixels or projected features, not both")
        cfg = self.config
        width = cfg.image_seq_length
        slots = ids == cfg.image_token_id
        if (slots & ~valid).any():
            raise ValueError("Patch slots cannot be hidden by padding")
        rows, cols = slots.nonzero(as_tuple=True)
        count, remainder = divmod(rows.numel(), width)
        if remainder or (count and (
                (rows.view(-1, width).diff(dim=1) != 0).any()
                or (cols.view(-1, width).diff(dim=1) != 1).any())):
            raise ValueError("Each tile requires a contiguous run of visible patch slots on one row")
        if device is None:
            device = self.embedding.weight.device
        source = pixels if features is None else features
        if source is None:
            if count:
                raise ValueError("Missing image tiles")
            return slots
        v = cfg.vision_config
        expected = ((count, v.num_channels, v.image_size, v.image_size) if features is None
                    else (count, width, cfg.text_config.hidden_size))
        if (not count or not isinstance(source, Tensor) or source.shape != expected
                or not source.is_floating_point() or source.device != device):
            raise ValueError(f"Expected {count} floating-point tiles on the model device with shape {expected}")
        return slots

    def forward_features(
        self, input_ids, pixel_values=None, *, attention_mask=None, position_ids=None,
        projected_image_features=None, past_key_values=None, use_cache=False, output_hidden_states=False,
        output_attentions=False, output_router_logits=False, _planned_suffix=False,
    ):
        """Merge the current tiles and run the decoder against immutable causal history.

        Positions count visible tokens for RoPE. Physical key offsets,
        including padding, determine chunk boundaries and NoPE temperature.
        The prefix planner is the only path that appends media to a cache.
        """
        ids = input_ids
        if (not isinstance(ids, Tensor) or ids.ndim != 2 or not ids.numel()
                or ids.dtype not in (torch.int32, torch.long) or ids.device != self.embedding.weight.device
                or ((ids < 0) | (ids >= self.config.vocab_size)).any()):
            raise ValueError("Expected in-vocabulary integer IDs [batch, time] on the model device")
        cache = past_key_values
        if cache is not None and not isinstance(cache, MultimodalCache):
            raise ValueError("Expected a multimodal cache")
        valid = _visibility(ids, attention_mask, cache)
        if not valid.any(1).all():
            raise ValueError("Every suffix must contain a visible token")
        if cache is None:
            mask = valid
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            cursor = valid.sum(1)
        else:
            mask, positions, cursor = cache.extend(valid)
            if not _planned_suffix and (pixel_values is not None or projected_image_features is not None
                                        or torch.isin(ids, ids.new_tensor(self.config.media_ids)).any()):
                raise ValueError("Only text tokens may follow a completed visual prompt")
        if position_ids is not None:
            if (position_ids.shape not in (ids.shape, (1, ids.size(1))) or position_ids.device != ids.device
                    or position_ids.dtype not in (torch.int32, torch.long) or (position_ids < 0).any()):
                raise ValueError("Expected nonnegative positions aligned to the input suffix")
            positions = position_ids.long().expand_as(ids)
            cursor = positions.gather(1, last_valid(valid)[:, None]).squeeze(1) + 1
        states = self.embedding(ids)
        image_hidden_states = None
        # A public decoding step already excluded all visual symbols above.
        if cache is None or _planned_suffix:
            slots = self.validate_media(ids, valid, pixel_values, projected_image_features)
            if pixel_values is not None:
                image_hidden_states = self.get_image_features(pixel_values)
                projected_image_features = self.multi_modal_projector(image_hidden_states)
            if projected_image_features is not None:
                states = states.masked_scatter(slots[..., None], projected_image_features.to(states.dtype))
        result = self.decoder.inspect(
            inputs_embeds=states, attention_mask=mask, position_ids=positions,
            past_key_values=None if cache is None else cache.kv, use_cache=use_cache,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )
        snapshot = MultimodalCache(result.past_key_values, mask.clone(), cursor) if use_cache else None
        return Llama4ModelOutput(result.last_hidden_state, snapshot, positions, image_hidden_states,
                                 projected_image_features, result.hidden_states, result.attentions, result.router_logits)

    def inspect(self, *args, **kwargs):
        return self.forward_features(*args, **kwargs)

    def forward(self, input_ids, pixel_values=None, **kwargs):
        return self.forward_features(input_ids, pixel_values, **kwargs).last_hidden_state


class Llama4ForConditionalGeneration(Llama4Model):
    """Generate only text from prompts containing arbitrary sequences of still images."""

    has_lm_head = True
    embedding_key = "language_model.model.embed_tokens.weight"
    lm_head_key = "language_model.lm_head.weight"

    @property
    def lm_head(self):
        return self.language_model.lm_head

    def get_output_embeddings(self):
        return self.lm_head

    def _loss(self, states, ids, labels, attention_mask, **options):
        if labels.shape != ids.shape or labels.dtype != torch.long or labels.device != ids.device:
            raise ValueError("Expected unshifted int64 targets aligned with the input IDs")
        labels = labels.masked_fill(torch.isin(ids, ids.new_tensor(self.config.media_ids)), -100)
        return shifted_loss(states, self.lm_head, labels, _visibility(ids, attention_mask, None), **options)

    def loss(self, input_ids, labels, *, attention_mask=None, vocab_chunk_size=None, token_chunk_size=256, **inputs):
        """Compute a text-only next-token loss without allocating logits at image positions."""
        if inputs.get("past_key_values") is not None:
            raise ValueError("Training requires a complete input sequence")
        result = self.forward_features(input_ids, attention_mask=attention_mask, **inputs)
        return self._loss(result.last_hidden_state, input_ids, labels, attention_mask,
                          vocab_chunk_size=vocab_chunk_size, token_chunk_size=token_chunk_size)

    def inspect(self, input_ids, pixel_values=None, *, labels=None, attention_mask=None, logits_to_keep=0, **inputs):
        """Inspect layer outputs, routing choices and physical KV in one forward call."""
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None and (logits_to_keep or inputs.get("past_key_values") is not None):
            raise ValueError("Label loss requires a complete input and all logits")
        result = self.forward_features(input_ids, pixel_values, attention_mask=attention_mask, **inputs)
        states = result.last_hidden_state
        loss = None if labels is None else self._loss(states, input_ids, labels, attention_mask)
        return Llama4ConditionalOutput(self.lm_head(states[:, -logits_to_keep:]), loss, *result[1:])

    def forward(self, input_ids, pixel_values=None, *, logits_to_keep=0, **inputs):
        return self.inspect(input_ids, pixel_values, logits_to_keep=logits_to_keep, **inputs).logits

    def _plan_cpu_prefix(self, prompt, block_size, *, image_hints=None):
        """Validate an owned CPU prompt without moving the tower or the input."""
        return prefix_llama4_vl.plan_prefix(
            self, prompt, block_size, device=torch.device("cpu"), image_hints=image_hints,
        )

    def plan_prefix(self, prompt, block_size):
        return prefix_llama4_vl.plan_prefix(self, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        return prefix_llama4_vl.cached_suffix(self, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        return prefix_llama4_vl.prefill_suffix(self, inputs, cache)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        """Return one next-token distribution per row at the last visible position."""
        output = self.forward_features(input_ids, **inputs, use_cache=True)
        snapshot = output.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(output.last_hidden_state[rows, last_valid(snapshot.key_mask)]), snapshot

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None, position_ids=None):
        """Append text IDs to an immutable snapshot and return every suffix logit."""
        if not isinstance(cache, MultimodalCache):
            raise ValueError("Text decoding requires a multimodal cache")
        output = self.forward_features(tokens, past_key_values=cache, attention_mask=attention_mask,
                                       position_ids=position_ids, use_cache=True)
        return self.lm_head(output.last_hidden_state), output.past_key_values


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
                logits = logits.clone()
                logits[:, self.config.media_ids] = -torch.inf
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
