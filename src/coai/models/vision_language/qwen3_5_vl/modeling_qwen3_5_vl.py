"""Qwen3.5 image and video conditioning for a hybrid autoregressive decoder.

Sources
-------
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://arxiv.org/abs/2412.06464

A request carries three different notions of progress. Physical columns
index causal K/V, rotary coordinates compress each merged image, and only
visible columns update the recurrent state. A hidden row in a padded
batch must never advance another request's convolution or delta state.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from ...language.qwen3_5 import Qwen3_5TextModel
from ...language.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from ..qwen3_vl.position import multimodal_positions, read_grid
from ..qwen3_vl.prefix_qwen3_vl import cached_inputs, prefix_rows
from ..qwen3_vl.vision import Qwen3VLVisionModel, VisualFeatures
from .configuration_qwen3_5_vl import Qwen3_5Config
from .processing_qwen3_5_vl import modality_ids


@dataclass(frozen=True)
class Qwen3_5Output:
    """Backbone results in physical input order, with request-local geometry."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    next_position: Tensor
    hidden_states: tuple[Tensor, ...] = ()
    attentions: tuple[Tensor | None, ...] = ()
    router_logits: tuple[Tensor, ...] = ()


@dataclass(frozen=True)
class Qwen3_5Loss:
    """Separate the primary text objective from optional draft supervision."""

    loss: Tensor
    language_loss: Tensor
    draft_loss: Tensor | None
    language_targets: int
    draft_targets: int


def partial_mrope(positions: Tensor, config: Qwen3_5Config, dtype: torch.dtype):
    """Construct [B,1,T,rotary_width] phases in the rotated subspace only.

    Band 0 uses time, band 1 height, band 2 width, then the pattern repeats.
    The unallocated tail belongs to time. Dividing by the full head width
    instead of the rotated width would change every nonzero frequency.
    """
    if positions.ndim != 3 or positions.size(0) != 3 or positions.dtype not in (torch.long, torch.int32):
        raise ValueError("Expected integer [3, batch, length] coordinates")
    cfg = config.text_config
    device = positions.device
    pairs = cfg.rotary_width // 2
    _, height, width = config.mrope_section
    axis = torch.zeros(pairs, device=device, dtype=torch.long)
    axis[1:3 * height:3] = 1
    axis[2:3 * width:3] = 2
    with torch.autocast(device_type=device.type, enabled=False):
        power = torch.arange(pairs, device=device, dtype=torch.float32) / pairs
        inverse = 1. / (cfg.rope_theta ** power)
        selected = positions.permute(1, 2, 0).index_select(-1, axis)
        angles = selected.float() * inverse
        phase = torch.cat((angles, angles), -1)[:, None]
        return phase.cos().to(dtype), phase.sin().to(dtype)


def _validate_modalities(config, ids, valid, token_types):
    if token_types is None:
        return
    if (token_types.shape != ids.shape or token_types.dtype not in (torch.int32, torch.long)
            or token_types.device != ids.device
            or not torch.equal(token_types, modality_ids(config, ids, valid))):
        raise ValueError("mm_token_type_ids must mark visible image and video slots with 1 and 2")


def _initialize(module, std):
    if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv3d)):
        nn.init.normal_(module.weight, std=std)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


@contextmanager
def _evaluation(model):
    modes = {part: part.training for part in model.modules()}
    try:
        model.eval()
        yield
    finally:
        for part, flag in modes.items():
            part.training = flag


class Qwen3_5PreTrainedModel(PreTrainedModel):
    """Load plain tensors with their stored dtypes and no remote Python."""

    config_class = Qwen3_5Config
    has_lm_head = False

    @property
    def embedding(self):
        backbone = self.model if self.has_lm_head else self
        return backbone.language_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Adopt tensor storage and regenerate nonpersistent rotary buffers.

        The public archive contains BF16 projections and selected FP32
        recurrence parameters. A module-wide cast would lose this distinction.
        MTP tensors are required exactly when the configuration requests them.
        """
        state = dict(weights)
        if not state or any(not isinstance(t, Tensor) or t.is_meta or not t.is_floating_point()
                            for t in state.values()):
            raise ValueError("Expected materialized floating-point tensors")
        tied = cls.has_lm_head and config.tie_word_embeddings
        left, right = "model.language_model.embed_tokens.weight", "lm_head.weight"
        if tied:
            if left not in state and right not in state:
                raise ValueError("Missing shared text embedding")
            if left in state and right in state and (
                state[left].dtype != state[right].dtype or not torch.equal(state[left], state[right])
            ):
                raise ValueError("Tied projection and embedding disagree")
            shared = state.get(left, state.get(right))
            state[left] = state[right] = shared
        elif cls.has_lm_head and left in state and right in state:
            # assign=True preserves aliases. Two names in a native archive
            # can still refer to a single table from a previously tied model.
            embedding, head = state[left], state[right]
            if embedding.device == head.device and embedding.data_ptr() == head.data_ptr():
                state[right] = head.clone()
        with torch.device("meta"):
            result = cls(config)
        result.load_state_dict(state, strict=True, assign=True)
        backbone = result.model if cls.has_lm_head else result
        backbone.language_model.rotary_emb = Qwen3_5TextRotaryEmbedding(config.text_config)
        if tied:
            result.lm_head.weight = result.embedding.weight
        result.to(device)
        if tied:
            result.lm_head.weight = result.embedding.weight
        return result.eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory), assign_device=device)
        return cls.from_state_dict(config, weights, device=device)

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        """Write an upstream-style directory with one copy of the tied embedding."""
        # Keep the native chunk width and attention backend when resuming
        # training. Exporting only the portable schema would reset both.
        data = self.config.to_dict()
        data["architectures"] = [type(self).__name__]
        save_weights(self, directory, data, max_shard_bytes=max_shard_bytes)


class Qwen3_5Model(Qwen3_5PreTrainedModel):
    """Inject merged visual features into the dense Qwen3.5 text tower."""

    text_model_class = Qwen3_5TextModel

    def __init__(self, config):
        super().__init__(config)
        if config.model_type != self.config_class.model_type:
            raise TypeError(f"Expected a {self.config_class.model_type} multimodal configuration")
        self.visual = Qwen3VLVisionModel(
            config.vision_config, backend=config.attention_backend, checkpointing=config.gradient_checkpointing,
        )
        self.visual.apply(lambda module: _initialize(module, config.vision_config.initializer_range))
        self.language_model = self.text_model_class(config.text_config)
        self._owner = object()

    @staticmethod
    def _valid(ids, mask, cache):
        """Accept a suffix mask or the complete, unchanged key history."""
        if mask is None:
            return torch.ones_like(ids, dtype=torch.bool)
        if (mask.device != ids.device or mask.ndim != 2 or len(mask) != len(ids)
                or not ((mask == 0) | (mask == 1)).all()):
            raise ValueError("Expected a binary attention mask on the input device")
        mask = mask.bool()
        if cache is not None and mask.size(1) == cache.length + ids.size(1):
            if not torch.equal(mask[:, :cache.length], cache.key_mask):
                raise ValueError("Cannot change historical key visibility")
            mask = mask[:, cache.length:]
        if mask.shape != ids.shape:
            raise ValueError("Mask must cover the suffix or the complete sequence")
        return mask

    def _check_cache(self, cache, owner, ids):
        if not isinstance(cache, MultimodalCache):
            raise TypeError("Expected a MultimodalCache")
        if cache.kv.owner != owner:
            raise ValueError("Cache belongs to a different model, stale weights or precision")
        if cache.kv.batch_size != len(ids) or cache.key_mask.device != ids.device or cache.length < 1:
            raise ValueError("Invalid cache batch, device or length")
        text = self.config.text_config
        if len(cache.kv.layers) != text.layers:
            raise ValueError("Missing hybrid cache layers")
        for kind, layer in zip(text.layer_types, cache.kv.layers):
            if kind == "linear_attention":
                shapes = {"memory": (len(ids), text.linear_num_value_heads,
                                     text.linear_key_head_dim, text.linear_value_head_dim)}
                if text.linear_conv_kernel_dim > 1:
                    channels = (2 * text.linear_num_key_heads * text.linear_key_head_dim
                                + text.linear_num_value_heads * text.linear_value_head_dim)
                    shapes["conv"] = (len(ids), channels, text.linear_conv_kernel_dim - 1)
                if "memory" in layer and layer["memory"].dtype != torch.float32:
                    raise ValueError("Gated DeltaNet requires FP32 memory")
            else:
                shape = (len(ids), text.num_key_value_heads, cache.length, text.head_dim)
                shapes = {"key": shape, "value": shape}
            if layer.keys() != shapes.keys() or any(
                layer[key].device != ids.device or layer[key].shape != shape for key, shape in shapes.items()
            ):
                raise ValueError(f"Inconsistent {kind} snapshot")

    def _fuse(self, ids, valid, cache, media):
        """Validate frame ownership before sending patches through the encoder."""
        config = self.config
        merge = config.vision_config.spatial_merge_size
        layouts = []
        for symbol, pixels, grid, features in media:
            if (pixels is not None and features is not None) or (
                (pixels is None and features is None) != (grid is None)
            ):
                raise ValueError("Supply a grid and exactly one source of visual features")
            layouts.append(read_grid(grid, merge, image=symbol == config.image_token_id))
        positions, cursor = multimodal_positions(config, ids, valid, *layouts)
        if cache is not None:
            positions = positions + cache.next_position[None, :, None]
            cursor = cursor + cache.next_position
        states = self.embedding(ids)
        for symbol, pixels, grid, features in media:
            if grid is None:
                continue
            if features is None:
                features = self.visual(pixels, grid)
            slots = ((ids == symbol) & valid).flatten().nonzero(as_tuple=True)[0]
            if features.residuals or features.embeddings.shape != (len(slots), states.size(-1)):
                raise ValueError("Expected one merged embedding per visual placeholder")
            states = states.flatten(0, 1).index_copy(
                0, slots, features.embeddings.to(states.dtype),
            ).view_as(states)
        return states, positions, cursor

    def _decode_layers(self, hidden, phases, visible, past, owner, use_cache, capture, attentions, routers):
        """Apply one shared rotary table only to the full attention layers."""
        model = self.language_model
        offset = 0 if past is None else past.length
        recompute = model.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (past is not None or use_cache):
            raise ValueError("Gradient checkpointing requires cache-free training")
        history, weights, snapshots, scores = [], [], [], []
        # A prefill without padding can take the native causal SDPA path.
        mask = None if visible.all() else visible
        recurrent = model.prepare_recurrent_batch(mask, hidden.size(1))
        for index, layer in enumerate(model.layers):
            if capture:
                history.append(hidden)
            options = dict(
                offset=offset, prefix=None if past is None else past.kv.layers[index],
                attention_mask=recurrent if layer.layer_type == "linear_attention" else mask,
                use_cache=use_cache, output_attentions=attentions,
            )
            if recompute:
                hidden, state, attn, router = checkpoint(layer, hidden, phases, use_reentrant=False, **options)
            else:
                hidden, state, attn, router = layer(hidden, phases, **options)
            if routers and router is not None:
                scores.append(router)
            if use_cache:
                snapshots.append(state)
            if attentions:
                weights.append(attn)
        hidden = model.norm(hidden)
        if capture:
            history.append(hidden)
        kv = DecoderCache(owner, visible.size(1), len(hidden), tuple(snapshots)) if use_cache else None
        return hidden, kv, tuple(history), tuple(weights), tuple(scores)

    def inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        pixel_values: Tensor | None = None, image_grid_thw: Tensor | None = None,
        pixel_values_videos: Tensor | None = None, video_grid_thw: Tensor | None = None,
        mm_token_type_ids: Tensor | None = None,
        past_key_values: MultimodalCache | None = None, use_cache: bool = False,
        append_media: bool = False, output_hidden_states: bool = False,
        output_attentions: bool = False, output_router_logits: bool = False,
    ) -> Qwen3_5Output:
        """Process packed media or advance an existing request with text.

        Use append_media only at complete span boundaries. Every row of a
        prefill must have at least one visible token. During decode a paused
        row retains its rotary cursor and both parts of its recurrent state.
        """
        return self._inspect(
            input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids, past_key_values=past_key_values,
            use_cache=use_cache, append_media=append_media,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )

    def _inspect(
        self, input_ids, *, attention_mask=None, pixel_values=None, image_grid_thw=None,
        pixel_values_videos=None, video_grid_thw=None, mm_token_type_ids=None,
        past_key_values=None, use_cache=False, append_media=False, output_hidden_states=False,
        output_attentions=False, output_router_logits=False, image_features: VisualFeatures | None = None,
        video_features: VisualFeatures | None = None,
    ):
        cfg = self.config
        if (input_ids.ndim != 2 or input_ids.dtype not in (torch.long, torch.int32)
                or not input_ids.numel() or input_ids.device != self.embedding.weight.device):
            raise ValueError("Expected integer [batch, length] token IDs on the model device")
        past = past_key_values
        owner = (self._owner, model_revision(self)) if past is not None or use_cache else None
        if past is not None:
            self._check_cache(past, owner, input_ids)
        valid = self._valid(input_ids, attention_mask, past)
        _validate_modalities(cfg, input_ids, valid, mm_token_type_ids)
        if past is None or append_media:
            if not valid.any(1).all():
                raise ValueError("Each prompt needs a visible token")
            media = (
                (cfg.image_token_id, pixel_values, image_grid_thw, image_features),
                (cfg.video_token_id, pixel_values_videos, video_grid_thw, video_features),
            )
            states, positions, cursor = self._fuse(input_ids, valid, past, media)
            visible = valid if past is None else torch.cat((past.key_mask, valid), dim=1)
        else:
            if any(value is not None for value in (
                pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, image_features, video_features,
            )) or (torch.isin(input_ids, input_ids.new_tensor(cfg.media_ids)) & valid).any():
                raise ValueError("Text decode cannot introduce media. Prefill a complete span instead.")
            visible, linear, cursor = past.extend(valid)
            positions = linear.unsqueeze(0).expand(3, -1, -1)
            states = self.embedding(input_ids)
        if (cursor > cfg.text_config.max_position_embeddings).any():
            raise ValueError("Multimodal position exceeds the configured context")
        positions = positions.masked_fill(~valid[None], 0)
        phases = partial_mrope(positions, cfg, states.dtype)
        hidden, kv, history, weights, routers = self._decode_layers(
            states, phases, visible, past, owner, use_cache, output_hidden_states, output_attentions,
            output_router_logits,
        )
        cache = MultimodalCache(kv, visible.clone(), cursor.clone()) if kv is not None else None
        return Qwen3_5Output(hidden, cache, positions, cursor, history, weights, routers)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class Qwen3_5ForConditionalGeneration(Qwen3_5PreTrainedModel):
    """Image, video and text to text with optional next-next-token prediction."""

    has_lm_head = True
    hybrid_prefix = True
    backbone_class = Qwen3_5Model

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = nn.Linear(config.text_config.dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            _initialize(self.lm_head, config.text_config.initializer_range)
        if config.mtp_num_hidden_layers:
            self.mtp = self._make_mtp(config.text_config, config.mtp_num_hidden_layers)

    @staticmethod
    def _make_mtp(text_config, depth):
        from .mtp import Qwen3_5MTP

        return Qwen3_5MTP(text_config, depth)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        """Return logits for all positions. Use prefill for last-visible logits."""
        return self.lm_head(self.model(input_ids, **inputs))

    def _targets(self, input_ids, labels, attention_mask):
        """Align text supervision to valid, unshifted positions before selecting the prediction horizon."""
        labels = input_ids if labels is None else labels
        if (labels.shape != input_ids.shape or labels.device != input_ids.device
                or labels.dtype not in (torch.int32, torch.long)):
            raise ValueError("Expected unshifted integer labels aligned with token IDs")
        valid = self.model._valid(input_ids, attention_mask, None)
        text = valid & ~torch.isin(input_ids, input_ids.new_tensor(self.config.media_ids))
        return valid, text, labels.long().masked_fill(~text, -100)

    def _loss_result(self, result, main, n_main, draft=None, n_draft=0, mtp_weight=0.):
        total = main if draft is None else main + mtp_weight * draft
        return Qwen3_5Loss(total, main, draft, n_main, n_draft)

    def training_loss(
        self, input_ids: Tensor, labels: Tensor | None = None, *,
        mtp_weight: float = 0., backend: str = "torch", token_chunk_size: int = 256,
        vocab_chunk_size: int = 4096, **inputs,
    ) -> Qwen3_5Loss:
        """Compute shifted, token-normalized cross entropy without a [B,T,V] allocation.

        Labels have the same layout as input_ids. Mask ignored targets with
        -100. The draft branch consumes the known next text token and predicts
        one step further. Neither objective scores visual tokens, crosses a
        padding gap, or reads the next row in the packed batch. The optional
        MTP loss is an auxiliary training recipe for this implementation.
        """
        if not math.isfinite(mtp_weight) or mtp_weight < 0 or (mtp_weight and not hasattr(self, "mtp")):
            raise ValueError("A positive MTP weight requires a configured draft head")
        if inputs.get("past_key_values") is not None or inputs.get("use_cache"):
            raise ValueError("Training requires complete cache-free examples")
        valid, text, targets = self._targets(input_ids, labels, inputs.get("attention_mask"))
        result = self.model.inspect(input_ids, **inputs)
        states = result.last_hidden_state

        def objective(hidden, expected):
            count = int((expected != -100).sum())
            if not count:
                return hidden.sum() * 0., 0
            value = linear_cross_entropy(
                hidden, self.lm_head.weight, expected, token_chunk_size=token_chunk_size,
                vocab_chunk_size=vocab_chunk_size, backend=backend,
            )
            return value, count

        main, n_main = objective(states[:, :-1], targets[:, 1:].masked_fill(~valid[:, :-1], -100))
        if not mtp_weight:
            return self._loss_result(result, main, n_main)
        if input_ids.size(1) < 3:
            return self._loss_result(result, main, n_main, states.sum() * 0.)

        # Keep all context columns aligned with the main sequence. Replace
        # teacher-forced visual slots with masked columns, never raw token
        # embeddings pretending to be a visual encoder output.
        usable = valid[:, :-2] & text[:, 1:-1]
        phases = partial_mrope(result.position_ids[:, :, :-2], self.config, states.dtype)
        draft = self.mtp(
            states[:, :-2], self.embedding(input_ids[:, 1:-1]), phases, attention_mask=usable,
        )
        auxiliary, n_aux = objective(draft, targets[:, 2:].masked_fill(~usable, -100))
        return self._loss_result(result, main, n_main, auxiliary, n_aux, mtp_weight)

    def loss(self, input_ids: Tensor, labels: Tensor | None = None, **inputs) -> Tensor:
        return self.training_loss(input_ids, labels, **inputs).loss

    supports_video_groups = True

    def plan_prefix(self, prompt: dict[str, Tensor], block_size: int, *, video_groups: bool = False):
        """Validate explicit modality markers even for a complete cache hit."""
        inputs = dict(prompt)
        token_types = inputs.pop("mm_token_type_ids", None)
        if token_types is not None:
            ids = inputs["input_ids"]
            valid = self.model._valid(ids, inputs.get("attention_mask"), None)
            _validate_modalities(self.config, ids, valid, token_types)
        return prefix_rows(self.model, inputs, block_size, video_groups=video_groups)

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
        with _evaluation(self):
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
