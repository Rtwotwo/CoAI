"""InternVL causal image-text fusion with native Llama and Qwen2 decoders.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/modeling_internvl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/config.json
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
from ...language.llama import LlamaModel
from ...language.qwen2 import Qwen2Model
from ..paligemma.modeling_paligemma import _valid_keys
from .configuration_internvl import InternVLConfig
from .prefix_internvl import cached_inputs, image_slots, prefix_rows
from .vision import InternVLMultiModalProjector, InternVLVisionModel, pixel_shuffle


class _DynamicRotary(nn.Module):
    """Recompute NTK frequencies from the current positions without mutable request state."""

    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, positions, dtype):
        cfg = self.config
        dim = cfg.head_dim
        limit = cfg.max_position_embeddings
        length = (positions.max() + 1).clamp_min(limit)
        factor = cfg.rope_scaling["factor"]
        stretch = factor * length / limit - (factor - 1)
        base = cfg.rope_theta * stretch ** (dim / (dim - 2))
        exponent = torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim
        angles = positions.float().unsqueeze(-1) * (1 / base ** exponent)
        phase = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)


class _DynamicQwen2Model(Qwen2Model):
    rotary_class = _DynamicRotary


class InternVLModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class _InternVLPreTrainedModel(PreTrainedModel):
    config_class = InternVLConfig
    has_lm_head = False

    @property
    def embedding(self):
        return self.language_model.embed_tokens

    def get_input_embeddings(self):
        return self.embedding

    @classmethod
    def _hf_keys(cls, weights):
        # Transformers 4.57.3 save_pretrained reverses its checkpoint conversion
        # mapping. The resulting SafeTensors keys differ from ref.state_dict().
        renames = {"language_model.model.": "language_model."}
        if cls.has_lm_head:
            renames = {
                "language_model.model.": "model.language_model.",
                "language_model.lm_head.": "lm_head.",
                "vision_tower.": "model.vision_tower.",
                "multi_modal_projector.": "model.multi_modal_projector.",
            }
        converted = {}
        for name, tensor in weights.items():
            for old, new in renames.items():
                if name.startswith(old):
                    name = new + name[len(old):]
                    break
            if name in converted:
                raise ValueError(f"Duplicate InternVL checkpoint key {name}")
            converted[name] = tensor
        return converted

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu", allow_hf_layout=True):
        """Load dense tensors strictly, preserving checkpoint precision and tied weights."""
        state = cls._hf_keys(weights) if allow_hf_layout else dict(weights)
        if any(not isinstance(x, Tensor) or x.is_meta or not x.is_floating_point()
               or x.layout != torch.strided for x in state.values()):
            raise ValueError("Expected dense floating-point weights")
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            embed, head = "model.language_model.embed_tokens.weight", "lm_head.weight"
            if embed in state and head in state:
                if state[embed].dtype != state[head].dtype or not torch.equal(state[embed], state[head]):
                    raise ValueError("Inconsistent tied token weights")
            elif allow_hf_layout and (embed in state or head in state):
                state[embed] = state[head] = state[embed if embed in state else head]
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
        return cls.from_state_dict(config, read_weights(files), device=device,
                                   allow_hf_layout=files[0].suffix != ".pt")

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class InternVLModel(_InternVLPreTrainedModel):
    """Replace context embeddings with projected tile patches in row-major prompt order."""

    pixel_shuffle = staticmethod(pixel_shuffle)

    def __init__(self, config: InternVLConfig):
        super().__init__(config)
        self.vision_tower = InternVLVisionModel(
            config.vision_config, attention_backend=config.attention_backend,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.multi_modal_projector = InternVLMultiModalProjector(config)
        decoder = LlamaModel if config.text_config.model_type == "llama" else Qwen2Model
        if config.dynamic_rope:
            decoder = _DynamicQwen2Model
        self.language_model = decoder(config.text_config)
        # RotaryBranchMixin checks the same ownership sentinel as decoder.inspect.
        self.language_model.owner = self.language_model._cache_owner

    def check_tiles(self, pixel_values, *, device=None):
        if device is None:
            device = self.embedding.weight.device
        cfg = self.config.vision_config
        if (not isinstance(pixel_values, Tensor) or pixel_values.ndim != 4 or not pixel_values.numel()
                or pixel_values.shape[1:] != (cfg.num_channels, *cfg.image_size)
                or not pixel_values.is_floating_point() or pixel_values.device != device):
            raise ValueError("Expected packed floating pixel_values [tiles, channels, height, width] on the model device")
        return len(pixel_values)

    def get_image_features(self, pixel_values: Tensor) -> Tensor:
        """Return [tiles, image_seq_length, text_width] without mixing tiles."""
        self.check_tiles(pixel_values)
        grid = self.config.vision_config.grid_size
        patches = self.vision_tower(pixel_values).last_hidden_state[:, 1:]
        merged = self.pixel_shuffle(patches.unflatten(1, (grid, grid)), self.config.downsample_ratio)
        return self.multi_modal_projector(merged.flatten(1, 2))

    def _fuse(self, ids, valid, pixels, features):
        if pixels is not None and features is not None:
            raise ValueError("Choose pixel_values or image_hidden_states")
        if features is not None:
            shape = (self.config.image_seq_length, self.config.text_config.hidden_size)
            if (not isinstance(features, Tensor) or features.ndim != 3 or features.shape[1:] != shape
                    or not features.numel() or not features.is_floating_point() or features.device != ids.device):
                raise ValueError("Expected projected image_hidden_states [tiles, image_seq_length, text_width]")
            count = len(features)
        else:
            count = 0 if pixels is None else self.check_tiles(pixels)
        markers = image_slots(self.config, ids, valid, count)
        states = self.embedding(ids)
        if pixels is not None:
            features = self.get_image_features(pixels)
        if features is not None:
            features = features.to(states.dtype)
            states = states.masked_scatter(markers[..., None], features)
        return states, features

    def inspect(
        self, input_ids: Tensor, *, pixel_values: Tensor | None = None, image_hidden_states: Tensor | None = None,
        attention_mask: Tensor | None = None, position_ids: Tensor | None = None, cache_position: Tensor | None = None,
        past_key_values: MultimodalCache | None = None, use_cache: bool = False, output_hidden_states: bool = False,
        output_attentions: bool = False, _planned_suffix: bool = False,
    ) -> InternVLModelOutput:
        """Physical cache slots include padding. Logical positions advance only on visible tokens."""
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.int32, torch.long)
                or input_ids.device != self.embedding.weight.device):
            raise ValueError("Expected integer input_ids [batch, time] on the model device")
        cache = past_key_values
        if cache is not None and not isinstance(cache, MultimodalCache):
            raise ValueError("Expected a multimodal cache")
        valid = _valid_keys(input_ids, attention_mask, cache)
        offset = 0 if cache is None else cache.length
        if cache_position is not None:
            physical = torch.arange(offset, offset + input_ids.size(1), device=input_ids.device)
            if (cache_position.dtype not in (torch.int32, torch.long) or cache_position.device != input_ids.device
                    or not torch.equal(cache_position, physical)):
                raise ValueError("cache_position must enumerate consecutive physical slots after the cache")
        if cache is None:
            if not valid.any(1).all():
                raise ValueError("Every prompt needs at least one visible token")
            keys = valid.clone()
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            cursor = valid.sum(1)
        else:
            if not _planned_suffix and (pixel_values is not None or image_hidden_states is not None
                                       or (input_ids == self.config.image_token_id).any()):
                raise ValueError("Cached continuation accepts text only")
            keys, positions, cursor = cache.extend(valid)
        if position_ids is not None:
            if (position_ids.shape not in (input_ids.shape, (1, input_ids.size(1)))
                    or position_ids.device != input_ids.device or position_ids.dtype not in (torch.long, torch.int32)
                    or (position_ids < 0).any()):
                raise ValueError("Expected nonnegative integer position_ids for current tokens")
            positions = position_ids.long().expand_as(input_ids)
            last = last_valid(valid)
            following = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1) + 1
            cursor = torch.where(last >= 0, following, cursor)
        states, features = self._fuse(input_ids, valid, pixel_values, image_hidden_states)
        decoded = self.language_model.inspect(
            inputs_embeds=states, attention_mask=keys, position_ids=positions,
            past_key_values=None if cache is None else cache.kv, use_cache=use_cache,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions,
        )
        snapshot = MultimodalCache(decoded.past_key_values, keys, cursor) if use_cache else None
        return InternVLModelOutput(decoded.last_hidden_state, snapshot, positions, features,
                                   decoded.hidden_states, decoded.attentions)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class InternVLForConditionalGeneration(RotaryBranchMixin, _InternVLPreTrainedModel):
    """Causal teacher forcing, cached decoding and reusable visual prefixes."""

    has_lm_head = True

    def __init__(self, config: InternVLConfig):
        super().__init__(config)
        self.model = InternVLModel(config)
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

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values)

    def inspect(self, input_ids, **inputs):
        """Expose the fused backbone result before vocabulary projection."""
        return self.model.inspect(input_ids, **inputs)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(self, input_ids, labels, *, attention_mask=None, vocab_chunk_size=None,
             token_chunk_size=256, **inputs):
        """Train from unshifted labels. Use -100 for the prompt and image slots."""
        states = self.model(input_ids, attention_mask=attention_mask, **inputs)
        return shifted_loss(states, self.lm_head, labels, _valid_keys(input_ids, attention_mask),
                            vocab_chunk_size=vocab_chunk_size, token_chunk_size=token_chunk_size)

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
        return self.inspect(**inputs, past_key_values=cache, use_cache=True, _planned_suffix=True)

    def _branch_phases(self, positions, config, dtype):
        # Branch coordinates repeat the same 1D cursor on each axis.
        return self.language_model.rotary_emb(positions[0], dtype)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        result = self.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        last = result.last_hidden_state[rows, last_valid(cache.key_mask)]
        return self.lm_head(last), cache

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None, position_ids=None, cache_position=None):
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, attention_mask=attention_mask,
                              position_ids=position_ids, cache_position=cache_position)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs):
        """Sample text tokens after a single visual prefill, preserving per-module training modes."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation length")
        if not max_new_tokens:
            return input_ids
        eos = _eos(self, eos_token_id)
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                scores, cache = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Prefix cache belongs to a different model")
                prefix = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                scores, cache = prefix.logits, prefix.cache
            parts = [input_ids]
            finished = input_ids.new_zeros(len(input_ids), dtype=torch.bool)
            for step in range(max_new_tokens):
                scores[:, self.config.image_token_id] = -torch.inf
                token = sample_next(scores, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos:
                    token = token.masked_fill(finished[:, None], eos[0])
                    finished |= torch.isin(token[:, 0], token.new_tensor(eos))
                parts.append(token)
                if step + 1 == max_new_tokens or (eos and finished.all()):
                    break
                logits, cache = self.decode(token, cache)
                scores = logits[:, -1]
            return torch.cat(parts, dim=1)
        finally:
            for module, mode in modes:
                module.training = mode
