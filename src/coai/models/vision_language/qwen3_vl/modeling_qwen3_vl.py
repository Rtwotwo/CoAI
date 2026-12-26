"""Dense Qwen3-VL for image, video and text inputs with a single language head.

Technical report https://arxiv.org/abs/2511.21631
Interchange target https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py

The vision tower replaces placeholder embeddings and supplies intermediate
residuals to the first decoder layers. The model reuses the native Qwen3
GQA and SwiGLU blocks. A request carries its own KV snapshot, padding mask
and rotary cursor, including when different requests interleave on one model.
"""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.branches import BranchPrefill, branch_context
from ....generation.multimodal import MultimodalCache
from ....generation.sampling import sample_next
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import shared_prefix_attention
from ...language.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, next_token_loss
from .configuration_qwen3_vl import Qwen3VLConfig
from .position import interleaved_rope, multimodal_positions, read_grid
from .prefix_qwen3_vl import cached_inputs, prefix_rows
from .vision import Qwen3VLVisionModel, VisualFeatures


class Qwen3VLOutput(NamedTuple):
    """Backbone states, optional KV snapshot and three-axis positions for this call."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    next_position: Tensor


class Qwen3VLPreTrainedModel(PreTrainedModel):
    """Strict local weight exchange for floating dense checkpoints."""

    config_class = Qwen3VLConfig
    has_lm_head = False

    @property
    def embedding(self) -> nn.Embedding:
        """Expose the text embedding for the shared checkpoint writer."""
        backbone = self.model if self.has_lm_head else self
        return backbone.language_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Adopt validated tensor storage. Clone input weights for independent training."""
        state = dict(weights)
        if not state or any(not isinstance(x, Tensor) or not x.is_floating_point() or x.is_meta
                            for x in state.values()):
            raise ValueError("Only materialized floating dense tensors are supported")
        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            source, projection = "model.language_model.embed_tokens.weight", "lm_head.weight"
            if source not in state and projection not in state:
                raise ValueError("Missing shared embedding")
            if source in state and projection in state and not torch.equal(state[source], state[projection]):
                raise ValueError("Tied embedding and vocabulary projection disagree")
            shared = state.get(source, state.get(projection))
            state[source] = state[projection] = shared
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        if tied:
            model.lm_head.weight = model.model.language_model.embed_tokens.weight
        model.to(device)
        if tied:
            model.lm_head.weight = model.model.language_model.embed_tokens.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory)), device=device)

    def save_safetensors(self, directory: str | Path, *, max_shard_bytes: int | None = None):
        """Export upstream tensor names and a nested config into a fresh directory."""
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


class Qwen3VLTextModel(nn.Module):
    """Run the causal stack and inject vision features after selected blocks."""

    def __init__(self, config: Qwen3VLConfig):
        super().__init__()
        text = config.text_config
        geometry = text.decoder_config(config.attention_backend, config.gradient_checkpointing)
        self.embed_tokens = nn.Embedding(text.vocab_size, text.hidden_size, padding_idx=text.pad_token_id)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(geometry, i) for i in range(text.num_hidden_layers))
        self.norm = Qwen3RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.gradient_checkpointing = config.gradient_checkpointing
        self.use_sdpa = config.attention_backend == "sdpa"
        self.config = text
        self.owner = object()

    def forward(
        self, states: Tensor, positions: Tensor, visible: Tensor,
        previous: DecoderCache | None, use_cache: bool,
        injections: list[tuple[Tensor, tuple[Tensor, ...]]],
    ) -> tuple[Tensor, DecoderCache | None]:
        if previous is not None and (previous.owner is not self.owner or previous.batch_size != len(states)
                                     or len(previous.layers) != len(self.layers)):
            raise ValueError("Cache belongs to a different model or batch")
        offset = previous.length if previous is not None else 0
        phases = interleaved_rope(positions, self.config, states.dtype)
        # An all-valid square prefill can use SDPA's implicit causal bias.
        # A single appended token sees the entire prefix. A multi-token
        # suffix needs a bottom-right causal mask even without padding.
        # Keep the full key validity tensor in the request either way.
        implicit = self.use_sdpa and (offset == 0 or states.size(1) == 1)
        key_mask = None if implicit and visible.all() else visible
        snapshots = []
        recompute = self.training and torch.is_grad_enabled() and self.gradient_checkpointing
        if recompute and (use_cache or previous is not None):
            raise ValueError("Activation checkpointing requires cache-free training")
        for index, layer in enumerate(self.layers):
            options = dict(
                offset=offset, prefix=None if previous is None else previous.layers[index],
                attention_mask=key_mask, use_cache=use_cache, output_attentions=False,
            )
            if recompute:
                states, snapshot, _, _ = checkpoint(layer, states, phases, use_reentrant=False, **options)
            else:
                states, snapshot, _, _ = layer(states, phases, **options)
            if use_cache:
                snapshots.append(snapshot)
            # Injection follows the block. Its own keys remain unchanged.
            # The next layer projects the enriched visual representation.
            for rows, residuals in injections:
                if index < len(residuals):
                    states = states.flatten(0, 1).index_add(
                        0, rows, residuals[index].to(states.dtype),
                    ).view_as(states)
        kv = DecoderCache(self.owner, offset + states.size(1), len(states), tuple(snapshots)) if use_cache else None
        return self.norm(states), kv


def _initialize(module: nn.Module, std: float):
    if isinstance(module, (nn.Embedding, nn.Linear, nn.Conv3d)):
        nn.init.normal_(module.weight, std=std)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()


class Qwen3VLModel(Qwen3VLPreTrainedModel):
    """Fuse complete media spans and advance a causal text decoder.

    Call inspect to access the token-to-coordinate map or a reusable prefix.
    Decode accepts text only. Supply the current suffix mask or the full key
    mask with an identical cached prefix. Prefix reuse can append whole media.
    """

    def __init__(self, config: Qwen3VLConfig):
        super().__init__(config)
        self.visual = Qwen3VLVisionModel(
            config.vision_config, backend=config.attention_backend, checkpointing=config.gradient_checkpointing,
        )
        self.language_model = Qwen3VLTextModel(config)
        self.visual.apply(lambda m: _initialize(m, config.vision_config.initializer_range))
        self.language_model.apply(lambda m: _initialize(m, config.text_config.initializer_range))

    @staticmethod
    def _valid(input_ids: Tensor, mask: Tensor | None, cache: MultimodalCache | None):
        if mask is None:
            return torch.ones_like(input_ids, dtype=torch.bool)
        if (mask.ndim != 2 or mask.device != input_ids.device or mask.size(0) != len(input_ids)
                or not ((mask == 0) | (mask == 1)).all()):
            raise ValueError("Expected binary attention mask aligned with the input rows")
        mask = mask.bool()
        if cache is not None and mask.size(1) == cache.length + input_ids.size(1):
            if not torch.equal(mask[:, :cache.length], cache.key_mask):
                raise ValueError("Cannot change an already cached attention mask")
            mask = mask[:, cache.length:]
        if mask.shape != input_ids.shape:
            raise ValueError("Attention mask length disagrees with input IDs")
        return mask

    def inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        pixel_values: Tensor | None = None, image_grid_thw: Tensor | None = None,
        pixel_values_videos: Tensor | None = None, video_grid_thw: Tensor | None = None,
        past_key_values: MultimodalCache | None = None, use_cache: bool = False,
        append_media: bool = False,
    ) -> Qwen3VLOutput:
        return self._inspect(
            input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            past_key_values=past_key_values, use_cache=use_cache, append_media=append_media,
        )

    def _inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        pixel_values: Tensor | None = None, image_grid_thw: Tensor | None = None,
        pixel_values_videos: Tensor | None = None, video_grid_thw: Tensor | None = None,
        image_features: VisualFeatures | None = None, video_features: VisualFeatures | None = None,
        past_key_values: MultimodalCache | None, use_cache: bool, append_media: bool,
    ) -> Qwen3VLOutput:
        """Share positions and fusion while keeping projected inputs private to prefix reuse."""
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.int32, torch.long):
            raise ValueError("Expected a nonempty integer prompt or suffix [batch, time]")
        if past_key_values is not None and not isinstance(past_key_values, MultimodalCache):
            raise TypeError("A multimodal cache must carry visibility and positions")
        valid = self._valid(input_ids, attention_mask, past_key_values)
        cfg = self.config
        states = self.language_model.embed_tokens(input_ids)
        injections = []
        if past_key_values is None or append_media:
            if not valid.any(dim=1).all():
                raise ValueError("Each prompt needs a visible token")
            media = (
                (cfg.image_token_id, pixel_values, image_grid_thw, image_features),
                (cfg.video_token_id, pixel_values_videos, video_grid_thw, video_features),
            )
            for _, pixels, grid, projected in media:
                if pixels is not None and projected is not None:
                    raise ValueError("Cannot combine raw pixels and projections for one modality")
                if (pixels is None and projected is None) != (grid is None):
                    raise ValueError("Supply pixels and grid together for each modality")
            merge = cfg.vision_config.spatial_merge_size
            images = read_grid(image_grid_thw, merge, image=True)
            videos = read_grid(video_grid_thw, merge, image=False)
            positions, cursor = multimodal_positions(cfg, input_ids, valid, images, videos)
            visible = valid
            for symbol, pixels, grid, projected in media:
                if grid is None:
                    continue
                rows = ((input_ids == symbol) & valid).flatten().nonzero(as_tuple=True)[0]
                features = self.visual(pixels, grid) if projected is None else projected
                states = states.flatten(0, 1).index_copy(
                    0, rows, features.embeddings.to(states.dtype),
                ).view_as(states)
                injections.append((rows, features.residuals))
            previous = None
            if past_key_values is not None:
                # A cache boundary always precedes a complete media item.
                # Translate all axes by the previous logical cursor. A grid
                # rarely advances by the physical number of slots it uses.
                origin = past_key_values.next_position
                positions = torch.where(valid[None], positions + origin[None, :, None], positions)
                cursor = cursor + origin
                previous = past_key_values.kv
                visible = torch.cat((past_key_values.key_mask, valid), dim=1)
        else:
            if any(x is not None for x in (pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw,
                                           image_features, video_features)):
                raise ValueError("Provide complete media during prefill only")
            if (torch.isin(input_ids, input_ids.new_tensor(cfg.media_ids)) & valid).any():
                raise ValueError("Only text may follow a cached multimodal prompt")
            visible, linear, cursor = past_key_values.extend(valid)
            positions = linear.unsqueeze(0).expand(3, -1, -1)
            previous = past_key_values.kv
        hidden, kv = self.language_model(states, positions, visible, previous, use_cache, injections)
        cache = MultimodalCache(kv, visible.clone(), cursor.clone()) if kv is not None else None
        return Qwen3VLOutput(hidden, cache, positions, cursor)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class Qwen3VLForConditionalGeneration(Qwen3VLPreTrainedModel):
    """Answer-only tuning, request-local prefill, continuation scoring and generation.

    This task consumes prepared media and integer IDs. The language projection
    is the only output head. Pass unshifted labels with ignored prompt positions
    to loss. Use prefill to project just the final valid state for each row.
    """

    has_lm_head = True

    def __init__(self, config: Qwen3VLConfig):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight
        else:
            _initialize(self.lm_head, config.text_config.initializer_range)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        """Return full logits for teacher forcing. Request snapshots via prefill or decode."""
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(
        self, input_ids: Tensor, labels: Tensor | None = None, *, vocab_chunk_size: int | None = None,
        token_chunk_size: int = 256, **inputs,
    ) -> Tensor:
        """Predict valid text targets only. Ignore padding, media and row boundaries.

        Vocabulary tiling avoids retaining full scores for every patch in a
        long visual prefill. Both paths use identical shifted supervision.
        """
        if input_ids.ndim != 2 or input_ids.size(1) < 2:
            raise ValueError("Need at least two positions for shifted loss")
        if labels is None:
            labels = input_ids.long()
        if labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device:
            raise ValueError("Provide aligned int64 labels with -100 at ignored positions")
        valid = self.model._valid(input_ids, inputs.get("attention_mask"), None)
        supervise = valid.clone()
        supervise[:, 1:] &= valid[:, :-1]
        for symbol in self.config.media_ids:
            supervise &= input_ids != symbol
        targets = labels.masked_fill(~supervise, -100)
        states = self.model(input_ids, **inputs)
        if vocab_chunk_size is not None:
            return linear_cross_entropy(
                states[:, :-1], self.lm_head.weight, targets[:, 1:],
                token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size,
            )
        return next_token_loss(self.lm_head(states), targets)

    def plan_prefix(self, prompt: dict[str, Tensor], block_size: int):
        """Validate media placement and choose complete cross-request boundaries."""
        return prefix_rows(self.model, prompt, block_size)

    def cached_suffix(self, row, matched, features, namespace):
        """Reuse pre-fusion image and video features after the last matching KV block."""
        return cached_inputs(self.model.visual, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache: MultimodalCache | None):
        """Append an unpadded suffix starting at a validated media boundary."""
        return self.model._inspect(**inputs, past_key_values=cache, use_cache=True, append_media=True)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, **inputs) -> tuple[Tensor, MultimodalCache]:
        """Project the last valid prompt position even for a right-padded batch."""
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        indices = torch.arange(input_ids.size(1), device=input_ids.device)
        last = indices.masked_fill(~cache.key_mask, -1).amax(1)
        selected = result.last_hidden_state[torch.arange(len(input_ids), device=input_ids.device), last]
        return self.lm_head(selected), cache

    @torch.no_grad()
    def decode(
        self, tokens: Tensor, cache: MultimodalCache, *, attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, MultimodalCache]:
        """Return next-token logits after each supplied suffix token and a new branch."""
        result = self.model.inspect(tokens, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    @torch.no_grad()
    def branch_logits(
        self, tokens: Tensor, cache: MultimodalCache, *, attention_mask: Tensor | None = None,
        tile_size: int = 128,
    ) -> Tensor:
        """Evaluate text continuations without duplicating or appending to prompt KV.

        Input shape is [batch, candidates, time]. Logits at time t predict
        the token at t+1. Use the prefill logits for the first answer token.
        For resumable branches use branch_prefill.
        See https://arxiv.org/abs/2402.05099 for the prefix decomposition.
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
        decoder = self.model.language_model
        if self.training:
            raise ValueError("Shared prefix scoring requires eval mode")
        if not isinstance(cache, MultimodalCache) or cache.kv.owner is not decoder.owner:
            raise ValueError("Cache belongs to a different model")
        if (tokens.ndim != 3 or not tokens.numel() or len(tokens) != cache.kv.batch_size
                or tokens.device != cache.key_mask.device or tokens.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected integer continuations [batch, candidates, time] on the cache device")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("Expected a boolean mask for each continuation")
        if ((tokens < 0) | (tokens >= self.config.vocab_size)
                | torch.isin(tokens, tokens.new_tensor(self.config.media_ids))).any():
            raise ValueError("Continuations must contain text IDs only")

        batch, choices, _ = tokens.shape
        steps = valid.long().cumsum(-1)
        origin, histories = branch_context(cache, valid, past)
        position = (origin + steps - 1).masked_fill(~valid, 1)
        positions = position.flatten(0, 1).unsqueeze(0).expand(3, -1, -1)
        states = decoder.embed_tokens(tokens.flatten(0, 1))
        phases = interleaved_rope(positions, decoder.config, states.dtype)
        layers = []
        for block, history in zip(decoder.layers, histories, strict=True):
            attention = block.self_attn
            projected = attention.project(block.input_layernorm(states), phases)
            if retain:
                layers.append(dict(key=projected[1], value=projected[2]))
            mixed = shared_prefix_attention(
                *(x.unflatten(0, (batch, choices)) for x in projected),
                history["key"], history["value"], prefix_mask=cache.key_mask,
                suffix_mask=valid, private=history.get("private"), tile_size=tile_size,
            )
            merged = mixed.flatten(0, 1).transpose(1, 2).flatten(2)
            states = states + attention.o_proj(merged)
            states = states + block.mlp(block.post_attention_layernorm(states))
        if retain:
            return BranchPrefill.project(decoder.norm(states), valid, self.lm_head, layers)
        return self.lm_head(decoder.norm(states)).unflatten(0, (batch, choices))

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, max_new_tokens: int, *, temperature: float = 0.,
        top_k: int | None = None, top_p: float = 1., eos_token_id: int | None = None,
        generator: torch.Generator | None = None, prefix_cache=None, namespace: str | None = None, **inputs,
    ) -> Tensor:
        """Generate only language tokens while preserving the original padded prompt."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Use a nonnegative generation budget")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and (type(eos) is not int or not 0 <= eos < self.config.vocab_size
                                or eos in self.config.media_ids):
            raise ValueError("Expected an in-vocabulary text EOS")
        modes = {layer: layer.training for layer in self.modules()}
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
            generated = [input_ids]
            finished = torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
            for step in range(max_new_tokens):
                logits[:, list(self.config.media_ids)] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos is not None:
                    token = token.masked_fill(finished[:, None], eos)
                    finished |= token[:, 0] == eos
                generated.append(token)
                if step + 1 == max_new_tokens or (eos is not None and finished.all()):
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(generated, 1)
        finally:
            for layer, mode in modes.items():
                layer.training = mode
