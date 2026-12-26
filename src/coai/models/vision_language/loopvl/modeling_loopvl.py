"""Nested LoopVL decoding with a single text output and per-invocation KV.

Architecture https://arxiv.org/abs/2609.38426
Reference https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin
Backbone https://github.com/huggingface/transformers/tree/v5.15.1/src/transformers/models/hrm_text

The reference generation loop recomputes the entire prefix. CoAI additionally
supports exact causal continuation from one snapshot per logical layer.
Only the vision features may be reused for a different instruction. Every
language prefix is bidirectional and its gate depends on that instruction.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....cache_utils import DecoderCache
from ....generation.branches import BranchPrefill, branch_context
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ...language.hrm_text.modeling_hrm_text import (
    HrmPreTrainedModel, HrmTextModel, binary_mask, initialize, last_valid, rotary_phases,
    shifted_loss, visibility,
)
from .configuration_loopvl import LoopVLConfig
from .prefix import cached_loop_inputs, plan_loop_prefix
from .processing_loopvl import LoopVLImageFeatures, layout
from .vision import PenguinVisionEncoder, VisionProjector, VisualAnchor, VisualGate


@dataclass(frozen=True)
class LoopVLCache(MultimodalCache):
    """KV in call-major, then layer-major order, including every repeated L visit."""

    revision: tuple

    def select(self, rows):
        branch = super().select(rows)
        return type(self)(branch.kv, branch.key_mask, branch.next_position, self.revision)


class LoopVLOutput(NamedTuple):
    """Optional diagnostics retain their graph only when explicitly requested."""

    last_hidden_state: Tensor
    position_ids: Tensor
    past_key_values: LoopVLCache | None
    invocation_states: tuple[Tensor, ...]
    visual_gates: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class LoopVLModel(HrmPreTrainedModel):
    """Refine a unified sequence of header, images, instruction and answer."""

    config_class = LoopVLConfig
    bidirectional_prompt = True

    def __init__(self, config):
        super().__init__(config)
        self.vision_encoder = PenguinVisionEncoder(config.vision_config)
        if config.freeze_vision:
            self.vision_encoder.requires_grad_(False)
        self.projector = VisionProjector(config)
        self.language_model = nn.Module()
        self.language_model.model = HrmTextModel(config.text_config)
        core = self.language_model.model
        core.visual_gate = VisualGate(config.text_config.hidden_size, config.gate_dim)
        core.visual_anchor = VisualAnchor(config)

    @property
    def embedding(self):
        return self.language_model.model.embed_tokens

    def _ids(self, ids, *, allow_images):
        bound = self.config.vocab_size + int(allow_images)
        if (ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.long, torch.int32)
                or ids.device != self.embedding.weight.device or ((ids < 0) | (ids >= bound)).any()):
            raise ValueError("Expected valid input IDs on the model device")

    def _phases(self, positions, dtype):
        text = self.config.text_config
        return rotary_phases(positions, text.head_dim, text.rope_theta, dtype, text.rope_parameters,
                             round_frequency=self.config.round_rotary_to_bfloat16)

    def _encode(self, pixel_values, grids):
        if self.config.freeze_vision:
            with torch.no_grad():
                features = self.vision_encoder(pixel_values, grids)
        else:
            features = self.vision_encoder(pixel_values, grids)
        projected = self.projector(features)
        return projected, tuple((h//m, w//m) for h, w, m in grids)

    @torch.no_grad()
    def prepare_images(self, pixel_values, grids):
        """Encode and project an image bank for one or more questions in eval mode."""
        if any(m.training for m in self.modules()):
            raise ValueError("Reusable image features require evaluation mode")
        features, shapes = self._encode(pixel_values, grids)
        return LoopVLImageFeatures(features, shapes, model_revision(self))

    def _check_cache(self, cache, batch):
        if (not isinstance(cache, LoopVLCache) or cache.kv.owner is not self.language_model.model.owner
                or cache.kv.batch_size != batch or cache.revision != model_revision(self)
                or len(cache.kv.layers) != self.config.text_config.num_hidden_layers):
            raise ValueError("Stale or incompatible LoopVL cache")

    def _prompt(
        self, ids, valid, token_type_ids, pixel_values, grids, image_features, image_counts, header_lengths,
    ):
        # CoAI's multimodal harness uses 0 for prompt and 1 for answer.
        # HRM's native text-only prefix convention is the reverse.
        if token_type_ids is None:
            prefix = valid
        else:
            answer = binary_mask(token_type_ids, ids.shape, ids.device, "token types") & valid
            prefix = valid & ~answer
            if (prefix & answer.long().cumsum(1).bool()).any():
                raise ValueError("Cannot place prefix tokens after an answer")
        if not prefix.any(1).all():
            raise ValueError("Each row needs a nonempty prefix")
        if image_features is not None:
            if (pixel_values is not None or grids is not None or self.training
                    or not isinstance(image_features, LoopVLImageFeatures)
                    or image_features.revision != model_revision(self)):
                raise ValueError("Stale, mixed or train-time image features")
            features, shapes = image_features.features, image_features.grids
        elif pixel_values is not None:
            features, shapes = self._encode(pixel_values, grids)
        elif grids is not None:
            raise ValueError("Image grids require packed pixels")
        else:
            features, shapes = None, ()
        counts = (0,) * len(ids) if image_counts is None else tuple(image_counts)
        headers = (0,) * len(ids) if header_lengths is None else tuple(header_lengths)
        axes, cursor, instruction, visual = layout(
            ids, valid, prefix, counts, shapes, headers, self.config.image_token_id,
        )
        embedded = self.embedding(ids.masked_fill(visual, 0))
        if features is not None:
            if features.shape != (sum(h*w for h, w in shapes), embedded.size(-1)):
                raise ValueError("Mismatched visual feature layout")
            embedded = embedded.masked_scatter(visual[..., None], features.to(embedded.dtype))
        return embedded, axes, cursor, prefix, instruction, visual

    def inspect(
        self, input_ids, *, attention_mask=None, token_type_ids=None, pixel_values=None, grids=None,
        image_features=None, image_counts=None, header_lengths=None, past_key_values=None, use_cache=False,
        output_invocations=False, output_attentions=False, backward_calls=None,
    ) -> LoopVLOutput:
        """Run an initial multimodal prompt or extend it with ordinary text only.

        backward_calls controls training graph truncation at module boundaries.
        All invocations run during the forward pass. Passing 2 then 5 for the
        H2L3 schedule selects the warmup endpoints in Section 2.1 of LoopVL.
        """
        past = past_key_values
        self._ids(input_ids, allow_images=past is None)
        core = self.language_model.model
        batch, time = input_ids.shape
        valid = (torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None
                 else binary_mask(attention_mask, input_ids.shape, input_ids.device, "attention mask"))
        gates = []
        inject = None
        if past is None:
            embedded, axes, cursor, prefix, instruction, visual = self._prompt(
                input_ids, valid, token_type_ids, pixel_values, grids, image_features, image_counts, header_lengths,
            )
            if pixel_values is not None or image_features is not None:
                original = embedded * self.config.text_config.embedding_scale
                # No response states enter this mean. Visual locations alone
                # receive the immutable projected anchor on each outer visit.
                def inject(states, cycle):
                    gate = core.visual_gate(states, instruction).masked_fill(~visual[..., None], 0.)
                    if output_invocations:
                        gates.append(gate.squeeze(-1))
                    return states + core.visual_anchor(original, gate, cycle)

            complete = valid
            # All-prompt batches need key padding only. Avoid expanding a
            # square boolean matrix for the common initial prefill.
            mask = (valid[:, None, None, :] if torch.equal(prefix, valid)
                    else visibility(valid, prefix, time))
        else:
            self._check_cache(past, batch)
            if any(x is not None for x in (
                token_type_ids, pixel_values, grids, image_features, image_counts, header_lengths,
            )):
                raise ValueError("A completed prefix accepts only text continuation")
            complete, positions, cursor = past.extend(valid)
            axes = positions[None].expand(2, -1, -1)
            embedded = self.embedding(input_ids)
            mask = visibility(complete, None, time)
        if (cursor > self.config.text_config.max_position_embeddings).any():
            raise ValueError("Multimodal positions exceed the rotary limit")
        hidden, layers, calls, weights = core.recurrence(
            embedded, self._phases(axes, embedded.dtype), mask, use_cache=use_cache,
            history=None if past is None else past.kv.layers, anchor=inject,
            output_attentions=output_attentions, output_invocations=output_invocations,
            backward_calls=backward_calls,
        )
        snapshot = None
        if use_cache:
            kv = DecoderCache(core.owner, complete.size(1), batch, layers)
            snapshot = LoopVLCache(kv, complete, cursor, model_revision(self))
        return LoopVLOutput(hidden, axes, snapshot, calls, tuple(gates), weights)

    def forward(self, input_ids, **options):
        return self.inspect(input_ids, **options).last_hidden_state


class LoopVLForConditionalGeneration(LoopVLModel):
    """Train on answer tokens and generate a single stream of text IDs."""

    def __init__(self, config):
        super().__init__(config)
        text = config.text_config
        self.language_model.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        initialize(self.language_model.lm_head, text.initializer_range)

    @property
    def output(self):
        return self.language_model.lm_head

    @property
    def lm_head(self):
        """Expose the language projection without registering a duplicate weight."""
        return self.output

    def plan_prefix(self, prompt, block_size):
        """The whole prompt forms one atomic block, regardless of block_size."""
        return plan_loop_prefix(self, prompt)

    def cached_suffix(self, row, matched, features, namespace):
        return cached_loop_inputs(self, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        if cache is not None:
            raise ValueError("A LoopVL prompt must be recomputed in full")
        return self.inspect(**inputs, use_cache=True)

    def restore_prefix(self, snapshot, revision):
        """Retain the model revision when private request rows are repacked."""
        return LoopVLCache(snapshot.kv, snapshot.key_mask, snapshot.next_position, revision)

    def forward(self, input_ids, **options):
        return self.output(super().forward(input_ids, **options))

    def loss(
        self, input_ids, labels, *, token_type_ids, attention_mask=None, vocab_chunk_size=None,
        token_chunk_size=256, **options,
    ):
        """Only answer positions contribute targets. Every prompt label is ignored."""
        state = self.inspect(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, **options)
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if labels.shape != input_ids.shape:
            raise ValueError("Labels must match the input token shape")
        labels = labels.masked_fill(~token_type_ids.bool(), -100)
        return shifted_loss(state.last_hidden_state, self.output, labels, valid,
                            token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size)

    @torch.no_grad()
    def prefill(self, input_ids, **inputs):
        state = self.inspect(input_ids, use_cache=True, **inputs)
        snapshot = state.past_key_values
        pos = last_valid(snapshot.key_mask)
        rows = torch.arange(len(pos), device=input_ids.device)
        return self.output(state.last_hidden_state[rows, pos]), snapshot

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None):
        if cache is None:
            raise ValueError("Prefill a complete LoopVL prompt before decoding")
        state = self.inspect(tokens, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        return self.output(state.last_hidden_state), state.past_key_values

    @torch.no_grad()
    def branch_logits(self, tokens, cache, *, attention_mask=None, tile_size=128):
        """Score independent answers against one read-only prompt per request."""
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
            raise ValueError("Expected eval mode and [batch, choices, time] tokens")
        batch, count, length = tokens.shape
        self._ids(tokens.flatten(0, 1), allow_images=False)
        self._check_cache(cache, batch)
        valid = (torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None
                 else binary_mask(attention_mask, tokens.shape, tokens.device, "candidate mask"))
        origin, histories = branch_context(cache, valid, past)
        end = origin + valid.long().cumsum(-1)
        if (end > self.config.text_config.max_position_embeddings).any():
            raise ValueError("Candidate positions exceed the rotary limit")
        positions = (end - 1).masked_fill(~valid, 0).flatten(0, 1)
        embedded = self.embedding(tokens.flatten(0, 1))
        hidden, layers, _, _ = self.language_model.model.recurrence(
            embedded, self._phases(positions, embedded.dtype), None, history=histories,
            branches=(cache.key_mask, valid, tile_size), use_cache=retain,
        )
        if retain:
            return BranchPrefill.project(hidden, valid, self.output, layers)
        return self.output(hidden.unflatten(0, (batch, count)))

    @torch.no_grad()
    def generate(
        self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
        eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs,
    ):
        """Append answer tokens while preserving the caller's prompt and training flags."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Use a nonnegative generation length")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and (type(eos) is not int or not 0 <= eos < self.config.vocab_size):
            raise ValueError("Invalid EOS token")
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                logits, state = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Cache belongs to a different model")
                cached = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                logits, state = cached.logits, cached.cache
            sequences = [input_ids]
            finished = input_ids.new_zeros(len(input_ids), dtype=torch.bool)
            for i in range(max_new_tokens):
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos is not None:
                    token = token.masked_fill(finished[:, None], eos)
                    finished |= token[:, 0] == eos
                sequences.append(token)
                if i + 1 == max_new_tokens or finished.all():
                    break
                step, state = self.decode(token, state)
                logits = step[:, -1]
            return torch.cat(sequences, dim=1)
        finally:
            for module, training in modes:
                module.training = training
