"""Gemma 3 image-to-text transformer with query-independent visual caching.

References
https://arxiv.org/abs/2503.19786
https://github.com/google/gemma_pytorch/blob/main/gemma/gemma3_model.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/modeling_gemma3.py

The vision branch and text decoder are separately reusable components.
A complete image span is one bidirectional island in a causal sequence.
Only tokens from the same span receive additional future visibility.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.branches import BranchPrefill, branch_context
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prompt_metadata
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import shared_prefix_attention
from ....nn.rotary_decoder import DecoderRotary
from ...language.gemma3 import Gemma3RMSNorm, Gemma3TextModel
from ...language.hrm_text.modeling_hrm_text import last_valid, shifted_loss
from ..paligemma.modeling_paligemma import PaliGemmaVisionModel, _valid_keys
from .configuration_gemma3_vl import Gemma3Config


@dataclass(frozen=True)
class Gemma3ImageCache(MultimodalCache):
    """Text and image KV after fusion. Entries may only be used by their owner."""

    revision: tuple

    def select(self, rows):
        result = super().select(rows)
        return type(self)(result.kv, result.key_mask, result.next_position, self.revision)


@dataclass(frozen=True)
class Gemma3ImageFeatures:
    """Projected patch groups before text fusion, one matrix per view."""

    values: Tensor
    revision: tuple

    def select(self, indices):
        rows = torch.as_tensor(indices, device=self.values.device)
        if (rows.ndim != 1 or not rows.numel() or rows.dtype not in (torch.long, torch.int32)
                or ((rows < 0) | (rows >= len(self.values))).any()):
            raise ValueError("Expected one or more valid image indices")
        return type(self)(self.values.index_select(0, rows), self.revision)


class Gemma3ModelOutput(NamedTuple):
    """Ordered vision outputs and request-local language diagnostics."""

    last_hidden_state: Tensor
    past_key_values: Gemma3ImageCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class Gemma3MultiModalProjector(nn.Module):
    """Pool the raster grid before RMS normalization and a bias-free projection.

    At published resolution the 64 by 64 patch grid reduces to 16 by 16.
    The stored projection matrix has shape [vision width, language width].
    """

    def __init__(self, config: Gemma3Config):
        super().__init__()
        vision = config.vision_config
        self.side = vision.image_size // vision.patch_size
        self.tokens = config.mm_tokens_per_image
        self.avg_pool = nn.AvgPool2d(self.side // int(self.tokens ** 0.5))
        self.mm_soft_emb_norm = Gemma3RMSNorm(vision.hidden_size, vision.layer_norm_eps)
        self.mm_input_projection_weight = nn.Parameter(
            torch.empty(vision.hidden_size, config.text_config.hidden_size)
        )
        # Enable vision gradients from the first training step on fresh
        # models. Loading a checkpoint replaces this initialization.
        nn.init.normal_(self.mm_input_projection_weight, std=config.initializer_range)

    def forward(self, patches):
        if patches.ndim != 3 or patches.size(1) != self.side ** 2:
            raise ValueError("Expected a complete SigLIP patch grid")
        grid = patches.transpose(1, 2).unflatten(-1, (self.side, self.side))
        pooled = self.avg_pool(grid.contiguous()).flatten(2).transpose(1, 2)
        states = self.mm_soft_emb_norm(pooled)
        weight = self.mm_input_projection_weight
        return (states.to(weight.dtype) @ weight).to(patches.dtype)


class Gemma3PreTrainedModel(PreTrainedModel):
    """Strict loading for native files and Transformers 4.57.3 checkpoint layouts."""

    config_class = Gemma3Config
    has_lm_head = False

    @property
    def embedding(self):
        return (self.model if self.has_lm_head else self).language_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Accept the original nested checkpoint keys or current Transformers keys.

        Materialize a meta model using the tensor dtypes in the archive.
        Nonpersistent frequency tables must be regenerated on a real device.
        """
        if not isinstance(config, Gemma3Config):
            raise TypeError("Expected Gemma3Config")
        mappings = (
            ("language_model.model.", "model.language_model."),
            ("language_model.lm_head.", "lm_head."),
            ("vision_tower.", "model.vision_tower."),
            ("multi_modal_projector.", "model.multi_modal_projector."),
        )
        state = {}
        for name, tensor in weights.items():
            if not isinstance(tensor, Tensor) or not tensor.is_floating_point() or tensor.is_meta:
                raise ValueError("Use materialized floating-point weights")
            if cls.has_lm_head:
                for old, new in mappings:
                    if name.startswith(old):
                        name = new + name[len(old):]
                        break
            if name in state:
                raise ValueError(f"Duplicate tensor after key conversion {name}")
            state[name] = tensor
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            key = "model.language_model.embed_tokens.weight"
            embedding, head = state.get(key), state.get("lm_head.weight")
            if embedding is None and head is None:
                raise ValueError("Missing tied vocabulary weights")
            if embedding is not None and head is not None and not torch.equal(embedding, head):
                raise ValueError("Disagreeing tied vocabulary weights")
            state[key] = state["lm_head.weight"] = head if embedding is None else embedding
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        text = (model.model if cls.has_lm_head else model).language_model
        text.rotary_emb = type(text.rotary_emb)(config.text_config)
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


class Gemma3Model(Gemma3PreTrainedModel):
    """Interleave projected images and ordinary scaled token embeddings."""

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = PaliGemmaVisionModel(config)
        self.multi_modal_projector = Gemma3MultiModalProjector(config)
        self.language_model = Gemma3TextModel(config.text_config)
        if config.freeze_vision:
            self.vision_tower.requires_grad_(False)

    def get_image_features(self, pixel_values):
        """Apply SigLIP separately to every view, without a CLS or pooling head."""
        if self.config.freeze_vision:
            with torch.no_grad():
                patches = self.vision_tower(pixel_values, pool=False).last_hidden_state
        else:
            patches = self.vision_tower(pixel_values, pool=False).last_hidden_state
        return self.multi_modal_projector(patches)

    def validate(self, ids, valid, types):
        cfg = self.config
        if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.long):
            raise ValueError("Expected nonempty integer [batch, time] token IDs")
        markers = ids == cfg.image_token_id
        if (((ids < 0) | (ids >= cfg.vocab_size)) & ~markers).any():
            raise ValueError("Text ID outside the vocabulary")
        if (markers & ~valid).any():
            raise ValueError("Visual markers cannot be hidden by padding")
        if types is not None and (types.shape != ids.shape or types.device != ids.device
                                  or not torch.equal(types, markers)):
            raise ValueError("Token types must mark exactly the image slots")
        # Validate each physical span before flattening the packed images.
        # Global placeholder counts cannot catch two wrong per-row lengths.
        edges = torch.nn.functional.pad(markers.to(torch.int32), (1, 1)).diff()
        starts = (edges == 1).nonzero(as_tuple=True)
        stops = (edges == -1).nonzero(as_tuple=True)
        if not ((stops[1] - starts[1]) == cfg.mm_tokens_per_image).all():
            raise ValueError("Each image needs one separate complete marker group")
        return markers, starts

    def validate_pixels(self, pixels, count):
        cfg = self.config.vision_config
        if count == 0 and pixels is None:
            return
        if (not count or not isinstance(pixels, Tensor)
                or pixels.shape != (count, cfg.num_channels, cfg.image_size, cfg.image_size)
                or not pixels.is_floating_point() or pixels.device != self.embedding.weight.device):
            raise ValueError("Expected one correctly sized floating image per marker group")

    def inspect(
        self, input_ids, *, pixel_values=None, attention_mask=None, token_type_ids=None,
        projected=None, past_key_values=None, use_cache=False, output_attentions=False,
        output_hidden_states=False, compact_cache=True,
    ):
        """Consume complete image runs and return a suffix-aligned output.

        Local windows count physical positions. In a padded batch logical
        rotary positions count only visible tokens. This preserves each
        row's phase when the scheduler moves it between batches.
        """
        if input_ids.ndim != 2 or input_ids.device != self.embedding.weight.device:
            raise ValueError("Use a two-dimensional token batch on the model device")
        past = past_key_values
        revision = model_revision(self) if use_cache or past is not None else None
        if past is not None and (not isinstance(past, Gemma3ImageCache) or past.revision != revision
                                 or past.kv.batch_size != len(input_ids)):
            raise ValueError("Stale or incompatible Gemma 3 image cache")
        valid = _valid_keys(input_ids, attention_mask, past)
        if past is None and not valid.any(1).all():
            raise ValueError("Each row needs a visible prompt")
        markers, starts = self.validate(input_ids, valid, token_type_ids)
        count = len(starts[0])
        if projected is None:
            self.validate_pixels(pixel_values, count)
            features = self.get_image_features(pixel_values) if count else None
        else:
            if (pixel_values is not None or self.training or not isinstance(projected, Gemma3ImageFeatures)
                    or projected.revision != model_revision(self) or not count):
                raise ValueError("Stale, mixed or training-time image projections")
            features = projected.values
            if (features.shape != (count, self.config.mm_tokens_per_image, self.config.text_config.hidden_size)
                    or features.device != input_ids.device or not features.is_floating_point()):
                raise ValueError("Image features do not match the marker layout")
        states = self.embedding(input_ids.masked_fill(markers, 0))
        if features is not None:
            states = states.masked_scatter(markers[..., None], features.to(states.dtype))
        base = 0 if past is None else past.next_position[:, None]
        steps = valid.long().cumsum(1) + base
        if (steps[:, -1] > self.config.text_config.max_position_embeddings).any():
            raise ValueError("Image-text sequence exceeds the context limit")
        positions = (steps - 1).masked_fill(~valid, 0)
        output = self.language_model.inspect(
            inputs_embeds=states, attention_mask=valid, token_type_ids=markers if count else None,
            position_ids=positions, past_key_values=past, use_cache=use_cache, compact_cache=compact_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        snapshot = None
        if use_cache:
            current = output.past_key_values
            snapshot = Gemma3ImageCache(current.kv, current.key_mask, steps[:, -1].clone(), revision)
        return Gemma3ModelOutput(output.last_hidden_state, snapshot, positions, features,
                                 output.hidden_states, output.attentions)

    def forward(self, input_ids, **inputs):
        return self.inspect(input_ids, **inputs).last_hidden_state


class Gemma3ForConditionalGeneration(Gemma3PreTrainedModel):
    """Gemma 3 with a text head, image-group visibility and branchable scoring."""

    has_lm_head = True
    image_token_types = True

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    @property
    def vision_tower(self):
        return self.model.vision_tower

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def multi_modal_projector(self):
        return self.model.multi_modal_projector

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values)

    @torch.no_grad()
    def prepare_images(self, pixel_values):
        """Create a question-independent bank ordered by image, then crop."""
        if any(layer.training for layer in self.modules()):
            raise ValueError("Reusable image features require evaluation mode")
        return Gemma3ImageFeatures(self.get_image_features(pixel_values), model_revision(self.model))

    def inspect(self, input_ids, **inputs):
        return self.model.inspect(input_ids, **inputs)

    def forward(self, input_ids, **inputs):
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(self, input_ids, labels, *, attention_mask=None, token_chunk_size=256,
             vocab_chunk_size=None, **inputs):
        """Train on unshifted answer labels. Use -100 for ignored text positions."""
        if labels.shape != input_ids.shape or labels.device != input_ids.device or labels.dtype != torch.long:
            raise ValueError("Expected int64 labels aligned with the inputs")
        valid = _valid_keys(input_ids, attention_mask)
        targets = labels.masked_fill(input_ids == self.config.image_token_id, -100)
        states = self.model(input_ids, attention_mask=valid, **inputs)
        return shifted_loss(states, self.lm_head, targets, valid, token_chunk_size=token_chunk_size,
                            vocab_chunk_size=vocab_chunk_size)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        """Project only the final visible state per row."""
        result = self.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return self.lm_head(result.last_hidden_state[rows, last_valid(cache.key_mask)]), cache

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None):
        """Append ordinary text tokens to an issued snapshot."""
        if cache is None:
            raise ValueError("Prefill a prompt before decoding")
        result = self.inspect(tokens, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    def plan_prefix(self, prompt, block_size):
        """Split causal text at block boundaries but never cut through an image.

        The image block's identity depends on processed pixels. Parent identity
        includes earlier text and images, so a question change before an image
        invalidates the contextual KV while leaving visual features reusable.
        """
        if "input_ids" not in prompt or prompt.keys() - {
            "input_ids", "pixel_values", "attention_mask", "token_type_ids",
        }:
            raise ValueError("Cache only raw Gemma 3 processor prompts")
        ids = prompt["input_ids"]
        host, valid, types, physical = prompt_metadata(prompt, self.embedding.weight.device)
        if ((~valid) & valid.long().cumsum(1).bool()).any():
            raise ValueError("Cached local-window prompts require nonempty left-padded rows")
        if (valid.sum(1) > self.config.text_config.max_position_embeddings).any():
            raise ValueError("The prompt exceeds the context limit")
        _, starts = self.model.validate(host, valid, types)
        pixels = prompt.get("pixel_values")
        self.model.validate_pixels(pixels, len(starts[0]))
        image, rows = 0, []
        for row, (tokens, mask) in enumerate(zip(host, valid, strict=True)):
            values, blocks = tokens[mask].tolist(), []
            compact = ids[row, -len(values):]
            begin = 0
            while begin < len(values):
                if values[begin] == self.config.image_token_id:
                    end = begin + self.config.mm_tokens_per_image
                    part = pixels[image:image + 1]
                    identity = block_identity([], kind="projection", grid=tuple(part.shape[1:]), pixels=part[0])
                    blocks.append(PrefixBlock(end, identity, "image", pixels=part))
                    image += 1
                else:
                    end = begin + 1
                    while (end < len(values) and end < begin + block_size
                           and values[end] != self.config.image_token_id):
                        end += 1
                    blocks.append(PrefixBlock(end, block_identity(values[begin:end])))
                begin = end
            rows.append(PrefixRow(compact, tuple(blocks)))
        return rows, physical

    def cached_suffix(self, row, matched, features, namespace):
        """Reuse only the missing suffix's pre-fusion images in request order."""
        images = [ProjectedInput(b.pixels[0], tuple(b.pixels.shape[1:]), b.identity)
                  for b in row.blocks[matched:] if b.kind == "image"]
        offset = row.blocks[matched - 1].stop if matched else 0
        inputs = {"input_ids": row.ids[None, offset:]}
        if images:
            def project(items):
                return self.get_image_features(torch.stack([x.pixels for x in items])).unbind(0)

            values = features.project(namespace, images, project).unflatten(0, (len(images), -1))
            inputs["projected"] = Gemma3ImageFeatures(values, model_revision(self.model))
        return inputs

    def restore_prefix(self, snapshot, revision):
        """Reattach the backbone revision after the tree repacks request rows."""
        return Gemma3ImageCache(self.language_model.compact(snapshot.kv), snapshot.key_mask,
                                snapshot.next_position, model_revision(self.model))

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        # Intermediate blocks must remain addressable at any legal
        # branching point. Evict local history only when issuing a request.
        previous = None if cache is None else Gemma3ImageCache(
            cache.kv, cache.key_mask, cache.next_position, model_revision(self.model)
        )
        return self.inspect(**inputs, past_key_values=previous, use_cache=True, compact_cache=False)

    @torch.no_grad()
    def branch_logits(self, tokens, cache, *, attention_mask=None, tile_size=128):
        """Read each grouped prompt tile once across multiple text continuations.

        Image self-attention has already completed in the prompt. Each new
        query sees the local prefix tail or the entire history according to
        its layer type. Sibling branches share no newly computed K or V.
        """
        return self._branches(tokens, cache, attention_mask, tile_size, retain=False)

    @torch.no_grad()
    def branch_prefill(self, tokens, cache, *, attention_mask=None, tile_size=128) -> BranchPrefill:
        """Return next logits and private KV for right-padded text branches.

        The prompt stays read-only. Use MultimodalHarness.fork to schedule
        different request lengths and issue isolated decoder snapshots.
        """
        return self._branches(tokens, cache, attention_mask, tile_size, retain=True)

    def _branches(self, tokens, cache, attention_mask, tile_size, *, retain, past=None):
        if self.training or tokens.ndim != 3 or not tokens.numel():
            raise ValueError("Expected eval mode and nonempty [batch, choices, time] tokens")
        batch, choices, time = tokens.shape
        if (not isinstance(cache, Gemma3ImageCache) or cache.revision != model_revision(self.model)
                or cache.kv.batch_size != batch):
            raise ValueError("Stale or incompatible Gemma 3 image cache")
        if (tokens.device != self.embedding.weight.device or tokens.dtype not in (torch.int32, torch.long)
                or ((tokens < 0) | (tokens >= self.config.vocab_size) | (tokens == self.config.image_token_id)).any()):
            raise ValueError("Candidates must contain text vocabulary IDs")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("Invalid candidate mask")
        cfg = self.config.text_config
        origin, histories = branch_context(cache, valid, past)
        end = origin + valid.long().cumsum(-1)
        if (end > cfg.max_position_embeddings).any():
            raise ValueError("Candidate exceeds the context limit")
        positions = (end - 1).masked_fill(~valid, 0).flatten(0, 1)
        states = self.embedding(tokens.flatten(0, 1))
        phases = self.language_model.rotary_emb(positions, states.dtype)
        layers, limits = [], []
        for layer, kind, history in zip(self.language_model.layers, cfg.layer_types, histories, strict=True):
            attention = layer.self_attn
            normed = layer.input_layernorm(states)

            def project(projection):
                return projection(normed).unflatten(-1, (-1, attention.head_dim)).transpose(1, 2)

            q = DecoderRotary.apply_rotation(attention.q_norm(project(attention.q_proj)), phases[kind])
            k = DecoderRotary.apply_rotation(attention.k_norm(project(attention.k_proj)), phases[kind])
            v = project(attention.v_proj)
            if retain:
                layers.append(dict(key=k, value=v))
                limits.append(cfg.sliding_window - 1 if kind == "sliding_attention" else None)
            output = shared_prefix_attention(
                *(x.unflatten(0, (batch, choices)) for x in (q, k, v)),
                history["key"], history["value"], suffix_mask=valid, private=history.get("private"),
                prefix_mask=cache.key_mask[:, cache.kv.length - history["key"].size(2):],
                tile_size=tile_size, scale=attention.scale, window_prefix=True,
                window=cfg.sliding_window if kind == "sliding_attention" else None,
            )
            delta = attention.o_proj(output.flatten(0, 1).transpose(1, 2).flatten(2))
            states = states + layer.post_attention_layernorm(delta)
            states = states + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(states)))
        if retain:
            return BranchPrefill.project(self.language_model.norm(states), valid, self.lm_head, layers, limits)
        return self.lm_head(self.language_model.norm(states).unflatten(0, (batch, choices)))

    @torch.no_grad()
    def generate(
        self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1., generator=None,
        eos_token_id=None, prefix_cache=None, namespace=None, **inputs,
    ):
        """Generate only vocabulary tokens and preserve the caller's module modes."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative number of tokens")
        if max_new_tokens == 0:
            return input_ids
        cfg = self.config
        eos = cfg.text_config.eos_token_id if eos_token_id is None else eos_token_id
        stops = [] if eos is None else list(eos) if isinstance(eos, (tuple, list)) else [eos]
        if any(type(i) is not int or not 0 <= i < cfg.vocab_size or i == cfg.image_token_id for i in stops):
            raise ValueError("Expected vocabulary stop IDs")
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("Namespace requires a prefix cache")
                logits, state = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Cache belongs to a different model")
                past = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                logits, state = past.logits, past.cache
            results = [input_ids]
            finished = torch.zeros(len(input_ids), device=input_ids.device, dtype=torch.bool)
            stop_ids = input_ids.new_tensor(stops)
            for step in range(max_new_tokens):
                if cfg.image_token_id < cfg.vocab_size:
                    logits[:, cfg.image_token_id] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if stops:
                    token = token.masked_fill(finished[:, None], stops[0])
                    finished |= torch.isin(token[:, 0], stop_ids)
                results.append(token)
                if step + 1 == max_new_tokens or finished.all():
                    break
                step_logits, state = self.decode(token, state)
                logits = step_logits[:, -1]
            return torch.cat(results, 1)
        finally:
            for module, training in modes:
                module.training = training
