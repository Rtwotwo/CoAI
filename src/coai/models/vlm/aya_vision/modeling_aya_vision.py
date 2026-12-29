"""Aya Vision with SigLIP crops, spatial packing and a causal language decoder.

Architecture and parameter names
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/aya_vision/modeling_aya_vision.py
https://huggingface.co/docs/transformers/en/model_doc/aya_vision

The projector merges each spatial neighborhood in row-major order. Only
the resulting token embeddings enter the decoder. Immutable request state
supports heterogeneous padding, prefix forks and mixed local/global layers.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ....losses import linear_cross_entropy
from ....modeling_causal import validate_suffix
from ...lm.cohere import CohereModel
from ...lm.cohere2 import Cohere2Model
from ...lm.cohere2.modeling_cohere2 import Cohere2PreTrainedModel, _initialize, _valid_mask
from ..paligemma.modeling_paligemma import SiglipVisionTransformer
from .configuration_aya_vision import AyaVisionConfig
from .prefix import compact_history, grouped_inputs, plan_rows, resolve_suffix, scatter_projected


@dataclass(frozen=True)
class AyaVisionCache(MultimodalCache):
    """Preserve model identity, numerical policy and logical cursors on row selection."""

    revision: tuple

    def select(self, rows: Tensor):
        selected = super().select(rows)
        return AyaVisionCache(selected.kv, selected.key_mask, selected.next_position, self.revision)


class AyaVisionOutput(NamedTuple):
    """Inspect the decoder, the packed feature grid and optional attention diagnostics."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class AyaVisionTower(nn.Module):
    """Stop at the selected SigLIP depth and skip the unused final normalization.

    The final normalization parameters are retained for strict interoperability.
    Index zero denotes the patch embedding, and the last encoder layer is -1.
    """

    def __init__(self, config):
        super().__init__()
        self.vision_model = SiglipVisionTransformer(config)
        self.depth = config.vision_feature_layer % (config.vision_config.num_hidden_layers + 1)

    def forward(self, pixel_values):
        tower = self.vision_model
        states = tower.embeddings(pixel_values)
        for index, layer in enumerate(tower.encoder.layers):
            if index >= self.depth:
                break
            if tower.encoder.gradient_checkpointing and self.training and torch.is_grad_enabled():
                states, _ = checkpoint(layer, states, False, use_reentrant=False)
            else:
                states, _ = layer(states, False)
        return states


class AyaVisionMultiModalProjector(nn.Module):
    """Map a square patch lattice to fewer tokens using neighborhood concatenation."""

    def __init__(self, config):
        super().__init__()
        self.factor = config.downsample_factor
        self.side = config.vision_config.image_size // config.vision_config.patch_size
        self.width = config.vision_config.hidden_size
        packed = self.width * self.factor ** 2
        intermediate = config.alignment_intermediate_size
        self.layernorm = nn.LayerNorm(packed, eps=config.adapter_layer_norm_eps)
        self.linear_1 = nn.Linear(packed, intermediate)
        self.linear_2 = nn.Linear(intermediate // 2, config.text_config.hidden_size)

    def pixel_shuffle(self, features):
        """Preserve both neighborhood order and within-neighborhood channel order."""
        if features.ndim != 3 or features.shape[1:] != (self.side ** 2, self.width):
            raise ValueError("Expected a full square lattice of patch embeddings")
        factor, side = self.factor, self.side // self.factor
        grid = features.reshape(len(features), side, factor, side, factor, self.width)
        return grid.permute(0, 1, 3, 2, 4, 5).reshape(len(features), side, side, -1)

    def forward(self, features):
        states = self.layernorm(self.pixel_shuffle(features))
        content, gate = self.linear_1(states).chunk(2, -1)
        return self.linear_2(content * F.silu(gate))


class AyaVisionModel(Cohere2PreTrainedModel):
    """Causal image-text model with one pass over crops before decoder chunking."""

    config_class = AyaVisionConfig

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = AyaVisionTower(config)
        self.multi_modal_projector = AyaVisionMultiModalProjector(config)
        self.vision_tower.apply(lambda module: _initialize(module, config.text_config.initializer_range))
        self.multi_modal_projector.apply(lambda module: _initialize(module, config.text_config.initializer_range))
        backbone = CohereModel if config.text_config.model_type == "cohere" else Cohere2Model
        self.language_model = backbone(config.text_config)

    @property
    def embedding(self):
        return self.language_model.embedding

    def get_image_features(self, pixel_values):
        """Return projected features as [crops, rows, columns, text_width]."""
        return self.multi_modal_projector(self.vision_tower(pixel_values))

    def _validate_runs(self, markers, valid, image_counts, crops):
        # A total count alone would allow one image to straddle two requests.
        # Check the endpoints of every contiguous run before scattering.
        if (markers & ~valid).any():
            raise ValueError("Image markers cannot occupy padding")
        padded = F.pad(markers, (1, 1))
        starts = (padded[:, 1:] & ~padded[:, :-1]).nonzero()
        stops = (~padded[:, 1:] & padded[:, :-1]).nonzero()
        length = self.config.image_seq_length
        if ((stops[:, 1] - starts[:, 1]) % length).any():
            raise ValueError("Each image requires a contiguous run of projected feature slots")
        counts = markers.sum(1) // length
        if image_counts is not None and (
            image_counts.dtype not in (torch.long, torch.int32)
            or not torch.equal(image_counts.to(counts.device), counts)
        ):
            raise ValueError("Image counts do not match the placeholder runs in each row")
        if counts.sum() != crops:
            raise ValueError("Image placeholder count does not match the supplied crops")

    def merge(self, input_ids, pixel_values=None, attention_mask=None, image_counts=None):
        """Merge a complete prompt in batch order, including adjacent crops."""
        validate_suffix(input_ids, 0, self.config.max_position_embeddings)
        if input_ids.device != self.embedding.weight.device:
            raise ValueError("Prompt and model must use the same device")
        if ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any():
            raise ValueError("Token ID outside the vocabulary")
        valid = _valid_mask(attention_mask, *input_ids.shape, input_ids.device)
        markers = input_ids == self.config.image_token_id
        if pixel_values is None:
            if markers.any() or (image_counts is not None and
                                not torch.equal(image_counts.to(input_ids.device), markers.sum(1))):
                raise ValueError("Image placeholders require matching pixel values")
            return self.embedding(input_ids), valid, None
        if pixel_values.ndim != 4:
            raise ValueError("Expected ordered image crops in NCHW layout")
        self._validate_runs(markers, valid, image_counts, len(pixel_values))
        features = self.get_image_features(pixel_values)
        embedded = self.embedding(input_ids)
        states = embedded.masked_scatter(markers[..., None], features.to(embedded.dtype))
        return states, valid, features

    def _validate_prefix(self, cache):
        if not isinstance(cache, AyaVisionCache) or cache.revision != model_revision(self):
            raise ValueError("Foreign or stale Aya Vision cache")

    def _run(self, states, valid, cache, use_cache, output_hidden_states=False, output_attentions=False):
        if cache is None:
            mask = valid
            cursor = valid.long().cumsum(1)
            positions = (cursor - 1).masked_fill(~valid, 1)
            following = cursor[:, -1].clone()
        else:
            mask, positions, following = cache.extend(valid)
        result = self.language_model.inspect(
            inputs_embeds=states, attention_mask=mask, position_ids=positions,
            past_key_values=None if cache is None else cache.kv, use_cache=use_cache,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions,
        )
        snapshot = None
        if use_cache:
            revision = model_revision(self) if cache is None else cache.revision
            snapshot = AyaVisionCache(result.past_key_values, mask.clone() if cache is None else mask,
                                      following, revision)
        return result, snapshot, positions

    def inspect(
        self, input_ids, pixel_values=None, attention_mask=None, image_counts=None, *,
        past_key_values=None, use_cache=False, output_hidden_states=False, output_attentions=False,
    ):
        """Run a complete prompt or append a fully described multimodal turn.

        Supply only the new positions in attention_mask. The previous key mask
        and rotary cursors belong to the supplied cache. A media span must be
        complete within one call. Internal prefill chunks may split that span.
        """
        if past_key_values is not None:
            self._validate_prefix(past_key_values)
        states, valid, features = self.merge(input_ids, pixel_values, attention_mask, image_counts)
        result, snapshot, positions = self._run(states, valid, past_key_values, use_cache,
                                     output_hidden_states, output_attentions)
        return AyaVisionOutput(result.last_hidden_state, snapshot, positions, features, result.hidden_states, result.attentions)

    def forward(self, input_ids, **kwargs):
        return self.inspect(input_ids, **kwargs).last_hidden_state

    @torch.no_grad()
    def prefill_hidden(self, input_ids, pixel_values=None, attention_mask=None, image_counts=None,
                       *, chunk_size=None, cache=None):
        """Collect the last valid hidden state without projecting the entire prompt."""
        if cache is not None:
            self._validate_prefix(cache)
        embedded, mask, _ = self.merge(input_ids, pixel_values, attention_mask, image_counts)
        width = input_ids.size(1) if chunk_size is None else chunk_size
        if type(width) is not int or width < 1:
            raise ValueError("Expected a positive decoder chunk size")
        end = torch.arange(input_ids.size(1), device=input_ids.device).masked_fill(~mask, -1).amax(1)
        if (end < 0).any():
            raise ValueError("Every request needs a visible token")
        rows = torch.arange(len(input_ids), device=input_ids.device)
        last = torch.zeros_like(embedded[:, 0])
        for start in range(0, input_ids.size(1), width):
            stop = start + width
            output, cache, _ = self._run(embedded[:, start:stop], mask[:, start:stop], cache, True)
            states = output.last_hidden_state
            offset = (end - start).clamp(0, states.size(1) - 1)
            selected = ((end >= start) & (end < stop))[:, None]
            last = torch.where(selected, states[rows, offset], last)
        return last, cache


class AyaVisionForConditionalGeneration(Cohere2PreTrainedModel):
    """Project merged visual and textual states into a single text vocabulary.

    The multimodal wrapper has an unscaled output projection, even when its
    decoder config carries a non-unit standalone language-model logit scale.
    """

    config_class = AyaVisionConfig
    embedding_key = "model.language_model.embed_tokens.weight"
    checkpoint_aliases = (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
        ("vision_tower.", "model.vision_tower."),
        ("multi_modal_projector.", "model.multi_modal_projector."),
    )

    def __init__(self, config):
        super().__init__(config)
        self.model = AyaVisionModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            _initialize(self.lm_head, config.text_config.initializer_range)

    @property
    def embedding(self):
        return self.model.embedding

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values)

    def forward(self, input_ids, pixel_values=None, attention_mask=None, image_counts=None):
        result = self.model.inspect(input_ids, pixel_values, attention_mask, image_counts)
        return self.lm_head(result.last_hidden_state)

    def loss(self, input_ids, labels=None, *, pixel_values=None, attention_mask=None,
             image_counts=None, vocab_chunk_size=None):
        """Supervise next-token text only, with optional vocabulary tiling.

        A visual token can predict the text following it. It never becomes
        a target. Set user and system labels to -100 for response-only SFT.
        """
        labels = input_ids if labels is None else labels
        if (input_ids.ndim != 2 or input_ids.size(1) < 2 or labels.shape != input_ids.shape
                or labels.dtype not in (torch.int32, torch.long) or labels.device != input_ids.device):
            raise ValueError("Training requires aligned token IDs and integer labels")
        valid = _valid_mask(attention_mask, *input_ids.shape, input_ids.device)
        hidden = self.model.inspect(input_ids, pixel_values, valid, image_counts).last_hidden_state
        mask = valid[:, :-1] & valid[:, 1:] & input_ids[:, 1:].ne(self.config.image_token_id)
        targets = labels[:, 1:].long().masked_fill(~mask, -100)
        if targets.eq(self.config.image_token_id).any():
            raise ValueError("Image markers cannot be text targets")
        if vocab_chunk_size is not None:
            return linear_cross_entropy(hidden[:, :-1], self.lm_head.weight, targets,
                                        vocab_chunk_size=vocab_chunk_size)
        scores = self.lm_head(hidden[:, :-1]).float().flatten(0, 1)
        total = F.cross_entropy(scores, targets.flatten(), reduction="sum")
        return total / targets.ne(-100).sum().clamp_min(1)

    @torch.no_grad()
    def prefill(self, input_ids, pixel_values=None, attention_mask=None, image_counts=None,
                *, chunk_size=None, cache=None):
        """Append a complete turn, optionally reusing a previous request snapshot."""
        last, snapshot = self.model.prefill_hidden(
            input_ids, pixel_values, attention_mask, image_counts, chunk_size=chunk_size, cache=cache,
        )
        return self.lm_head(last), snapshot

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None):
        """Append text only. Use prefill with a cache to add more images."""
        self.model._validate_prefix(cache)
        states, valid, _ = self.model.merge(tokens, attention_mask=attention_mask)
        output, snapshot, _ = self.model._run(states, valid, cache, True)
        return self.lm_head(output.last_hidden_state), snapshot

    def plan_prefix(self, prompt, block_size):
        """Plan independent crop identities and contextual prefix boundaries."""
        return plan_rows(self.model, prompt, block_size)

    def plan_staged_prefix(self, prompt, block_size, staging_bytes):
        """Stage dense CHW crops in bounded runs for prefix fingerprinting."""
        return plan_rows(self.model, prompt, block_size, staging_bytes=staging_bytes)

    def grouped_suffix_inputs(self, rows, counts, width, features, namespace):
        """Prepare one contiguous batch of text and crop suffixes for the prefix store."""
        return grouped_inputs(self, rows, counts, width, features, namespace)

    def cached_suffix(self, row, matched, features, namespace):
        """Gather projections in suffix order without re-encoding repeated crops."""
        return resolve_suffix(self, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache, *, reader=None):
        """Return columns for tree insertion, optionally keeping the parent external."""
        ids = inputs["input_ids"]
        projected = inputs.get("projected")
        if projected is None:
            states, valid, _ = self.model.merge(**inputs)
        else:
            states = scatter_projected(self.model, ids, projected)
            valid = _valid_mask(inputs.get("attention_mask"), *ids.shape, ids.device)
        if reader is not None:
            if cache is not None:
                raise ValueError("A streamed tree read cannot also use packed history")
            mask, positions, following = reader.coordinates(valid)
            hidden, owner, layers = self.model.language_model._stream_suffix(states, mask, positions, reader)
            # This internal snapshot describes only newly published columns.
            # The executor joins the original history when issuing live KV.
            local = DecoderCache(owner, ids.size(1), len(ids), layers)
            snapshot = MultimodalCache(local, valid, following)
            return AyaVisionOutput(hidden, snapshot, positions, None, (), ())
        if cache is None:
            mask = valid
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            following = valid.long().sum(1)
        else:
            mask, positions, following = cache.extend(valid)
        result = self.model.language_model.inspect(
            inputs_embeds=states, attention_mask=mask, position_ids=positions,
            past_key_values=None if cache is None else cache.kv, use_cache=True, compact_cache=False,
        )
        snapshot = MultimodalCache(result.past_key_values, mask, following)
        return AyaVisionOutput(result.last_hidden_state, snapshot, positions, None, (), ())

    def restore_prefix(self, snapshot, revision):
        """Issue a compact private cache only after the persistent tree has been updated."""
        kv = compact_history(self.config.text_config, snapshot.kv)
        return AyaVisionCache(kv, snapshot.key_mask, snapshot.next_position, model_revision(self.model))

    @torch.no_grad()
    def branch_logits(self, tokens, cache, *, attention_mask=None, tile_size=128):
        """Evaluate several candidates with shared reads of each retained KV layer."""
        if self.training:
            raise ValueError("Call eval() before shared candidate scoring")
        self.model._validate_prefix(cache)
        if (tokens.ndim != 3 or not tokens.numel() or tokens.dtype not in (torch.long, torch.int32)
                or tokens.device != cache.key_mask.device or tokens.size(0) != cache.kv.batch_size
                or ((tokens < 0) | (tokens >= self.config.vocab_size)
                    | (tokens == self.config.image_token_id)).any()):
            raise ValueError("Expected text candidates [batch, choices, time]")
        if attention_mask is not None and attention_mask.shape != tokens.shape:
            raise ValueError("The candidate mask must align with every branch")
        mask = None if attention_mask is None else attention_mask.flatten(0, 1)
        valid = _valid_mask(mask, *tokens.flatten(0, 1).shape, tokens.device).view_as(tokens)
        return self.lm_head(self.model.language_model.branches(tokens, cache, valid, tile_size))

    @torch.no_grad()
    def generate(
        self, input_ids, max_new_tokens=16, *, pixel_values=None, attention_mask=None, image_counts=None,
        chunk_size=None, temperature=0., top_k=None, top_p=1., generator=None, eos_token_id=None,
    ):
        """Return only generated text. Finished rows emit padding until the batch stops."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative number of new tokens")
        if not max_new_tokens:
            return input_ids[:, :0].clone()
        if input_ids.size(1) + max_new_tokens - 1 > self.config.max_position_embeddings:
            raise ValueError("Requested generation exceeds the context limit")
        cfg = self.config.text_config
        eos = cfg.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and (type(eos) is not int or not 0 <= eos < cfg.vocab_size
                                or eos == self.config.image_token_id):
            raise ValueError("Invalid end-of-sequence token")
        training = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            scores, cache = self.prefill(input_ids, pixel_values, attention_mask, image_counts,
                                         chunk_size=chunk_size)
            done = torch.zeros(len(scores), 1, dtype=torch.bool, device=scores.device)
            result = []
            for step in range(max_new_tokens):
                scores[:, self.config.image_token_id] = -torch.inf
                token = sample_next(scores, temperature, top_k=top_k, top_p=top_p, generator=generator)
                active = ~done
                if eos is not None:
                    token = token.masked_fill(done, cfg.pad_token_id if cfg.pad_token_id is not None else eos)
                    done = done | token.eq(eos)
                result.append(token)
                if step + 1 == max_new_tokens or (eos is not None and done.all()):
                    break
                values, cache = self.decode(token, cache, attention_mask=active)
                scores = values[:, -1]
            return torch.cat(result, 1)
        finally:
            for module, mode in training:
                module.training = mode
