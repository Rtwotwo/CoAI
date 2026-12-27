"""PaliGemma and PaliGemma 2 with native SigLIP and PrefixLM attention.

Architecture sources
https://arxiv.org/abs/2407.07726
https://arxiv.org/abs/2412.03555
https://github.com/google-research/big_vision/tree/main/big_vision/models/proj/paligemma

Interchange and numerical reference
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/paligemma
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/siglip

An image contributes one token per SigLIP patch. Image patches and the
question form a jointly bidirectional prompt. The supervised suffix uses
causal attention and can extend a cached prompt one or many tokens at a
time. Updating any question token can change every higher-layer image
key. Only complete identical prompts are eligible for cross-request KV
reuse. Vision features alone can be reused across unrelated questions.
"""

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.branches import BranchPrefill, branch_context
from ....generation.multimodal import MultimodalCache
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity
from ....generation.prefix.store import model_revision
from ....generation.sampling import sample_next
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import shared_prefix_attention
from .configuration_paligemma import PaliGemmaConfig, PaliGemmaTextConfig, PaliGemmaVisionConfig


class PaliGemmaVisionOutput(NamedTuple):
    """Post-normalized patch tokens, optional pooling and layer diagnostics."""

    last_hidden_state: Tensor
    pooler_output: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class PaliGemmaOutput(NamedTuple):
    """Backbone output. Projected features follow packed image order."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


def _gelu(x: Tensor, activation: str) -> Tensor:
    """Use the same tanh approximation in SigLIP and Gemma when requested."""
    return F.gelu(x, approximate="tanh" if activation == "gelu_pytorch_tanh" else "none")


class SiglipVisionEmbeddings(nn.Module):
    """Nonoverlapping patch projection with learned row-major positions."""

    def __init__(self, config: PaliGemmaVisionConfig):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, kernel_size=config.patch_size,
            stride=config.patch_size, bias=True,
        )
        self.position_embedding = nn.Embedding(config.num_image_tokens, config.hidden_size)

    def forward(self, pixels: Tensor) -> Tensor:
        cfg = self.config
        size = (cfg.num_channels, cfg.image_size, cfg.image_size)
        if (pixels.ndim != 4 or pixels.shape[1:] != size or not pixels.size(0)
                or not pixels.is_floating_point() or pixels.device != self.patch_embedding.weight.device):
            raise ValueError(f"Expected a nonempty batch of normalized images {size} on the model device")
        patches = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        patches = patches.flatten(2).transpose(1, 2)
        return patches + self.position_embedding.weight[None].to(patches.dtype)


class SiglipAttention(nn.Module):
    """Independent full self-attention inside each image, with no class token."""

    def __init__(self, config: PaliGemmaVisionConfig, backend: str):
        super().__init__()
        self.backend = backend
        self.heads = config.num_attention_heads
        self.width = config.hidden_size // self.heads
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, states: Tensor, output_attentions: bool):
        def project(layer):
            return layer(states).unflatten(-1, (self.heads, self.width)).transpose(1, 2)

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        dropout = self.dropout if self.training else 0.
        weights = None
        if self.backend == "sdpa" and not output_attentions:
            values = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            scores = (q @ k.transpose(-2, -1)) * self.width ** -0.5
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            values = F.dropout(weights, p=dropout, training=self.training) @ v
        return self.out_proj(values.transpose(1, 2).flatten(2)), weights


class SiglipMLP(nn.Module):
    def __init__(self, config: PaliGemmaVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = config.hidden_act

    def forward(self, states: Tensor) -> Tensor:
        return self.fc2(_gelu(self.fc1(states), self.activation))


class SiglipEncoderLayer(nn.Module):
    """Pre-normalized visual attention and feed-forward residuals."""

    def __init__(self, config, backend):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = SiglipAttention(config, backend)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(self, states: Tensor, output_attentions: bool):
        residual, weights = self.self_attn(self.layer_norm1(states), output_attentions)
        states = states + residual
        return states + self.mlp(self.layer_norm2(states)), weights


class SiglipEncoder(nn.Module):
    """Stack vision blocks with optional activation recomputation."""

    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            SiglipEncoderLayer(config.vision_config, config.attention_backend)
            for _ in range(config.vision_config.num_hidden_layers)
        )
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(self, states: Tensor, output_hidden_states: bool, output_attentions: bool):
        history, attention = [], []
        for layer in self.layers:
            if output_hidden_states:
                history.append(states)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                states, weights = checkpoint(layer, states, output_attentions, use_reentrant=False)
            else:
                states, weights = layer(states, output_attentions)
            if output_attentions:
                attention.append(weights)
        if output_hidden_states:
            history.append(states)
        return states, tuple(history), tuple(attention)


class SiglipPoolingHead(nn.Module):
    """Optional learned attention probe for SigLIP archives that include it.

    The language model consumes patch tokens directly. The probe remains
    available to callers inspecting the visual tower independently.
    """

    def __init__(self, config):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.attention = nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(self, states):
        probe = self.probe.expand(states.size(0), -1, -1)
        pooled, _ = self.attention(probe, states, states, need_weights=False)
        return (pooled + self.mlp(self.layernorm(pooled)))[:, 0]


class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        vision = config.vision_config
        self.embeddings = SiglipVisionEmbeddings(vision)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(vision.hidden_size, eps=vision.layer_norm_eps)
        self.head = SiglipPoolingHead(vision) if vision.vision_use_head else None

    def forward(
        self, pixel_values: Tensor, *, output_hidden_states: bool = False,
        output_attentions: bool = False, pool: bool = True,
    ) -> PaliGemmaVisionOutput:
        patches = self.embeddings(pixel_values)
        states, history, attention = self.encoder(patches, output_hidden_states, output_attentions)
        states = self.post_layernorm(states)
        pooled = self.head(states) if pool and self.head is not None else None
        return PaliGemmaVisionOutput(states, pooled, history, attention)


class PaliGemmaVisionModel(nn.Module):
    """The SigLIP vision branch, preserving the nested public parameter names."""

    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values: Tensor, **options) -> PaliGemmaVisionOutput:
        return self.vision_model(pixel_values, **options)


class PaliGemmaMultiModalProjector(nn.Module):
    """Align the vision embedding with the scale of unnormalized token embeddings."""

    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.linear = nn.Linear(config.vision_config.hidden_size, config.text_config.hidden_size)
        self.divisor = config.text_config.hidden_size ** 0.5

    def forward(self, states):
        return self.linear(states) / self.divisor


class PaliGemmaRMSNorm(nn.Module):
    """Gemma stores offsets from unit scale and performs the reduction in FP32."""

    def __init__(self, config: PaliGemmaTextConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.eps = config.rms_norm_eps

    def forward(self, states: Tensor) -> Tensor:
        x = states.float()
        normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * (1. + self.weight.float())).to(states.dtype)


class PaliGemmaRotaryEmbedding(nn.Module):
    """One-based Gemma positions and half-split rotary channel pairs."""

    def __init__(self, config):
        super().__init__()
        self.width = config.head_dim
        self.theta = config.rope_theta

    def forward(self, positions: Tensor, dtype: torch.dtype):
        with torch.autocast(device_type=positions.device.type, enabled=False):
            bands = torch.arange(0, self.width, 2, device=positions.device, dtype=torch.float32)
            frequencies = 1. / self.theta ** (bands / self.width)
            angle = positions.float().unsqueeze(-1) * frequencies
            phase = torch.cat((angle, angle), dim=-1).unsqueeze(1)
            return phase.cos().to(dtype), phase.sin().to(dtype)

    @staticmethod
    def rotate(x: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        first, second = x.chunk(2, dim=-1)
        cosine, sine = phases
        return x * cosine.to(x.dtype) + torch.cat((-second, first), dim=-1) * sine.to(x.dtype)


def prefix_lm_mask(
    key_mask: Tensor, prefix: Tensor, query_length: int, *, window: int | None = None,
) -> Tensor:
    """Return a [batch, 1, query, key] boolean allowance mask.

    All prefix positions are mutually visible. A suffix can see all prefix
    keys and its own causal past. Queries occupy the final query_length
    physical slots, including in multi-token cached calls. The optional
    window limits answer history only. It leaves the full prompt visible.
    """
    if (key_mask.ndim != 2 or key_mask.dtype != torch.bool or prefix.shape != key_mask.shape
            or prefix.dtype != torch.bool or prefix.device != key_mask.device
            or query_length < 1 or query_length > key_mask.size(1)):
        raise ValueError("Expected aligned boolean key and prefix masks and a valid query length")
    columns = key_mask.size(1)
    keys = torch.arange(columns, device=key_mask.device)
    queries = keys[-query_length:]
    # Shift only the query vector for the lower bound. Materializing one
    # int64 distance per pair would dominate the prefix mask allocation.
    causal = keys <= queries[:, None]
    if window is not None:
        if type(window) is not int or window < 1:
            raise ValueError("Use a positive answer window")
        if window < columns:
            causal &= keys > (queries - window)[:, None]
    return key_mask[:, None, None, :] & (prefix[:, None, None, :] | causal[None, None])


class PaliGemmaMLP(nn.Module):
    """GEGLU with independent gate, up and down projections."""

    def __init__(self, config):
        super().__init__()
        self.activation = config.hidden_activation
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(_gelu(self.gate_proj(x), self.activation) * self.up_proj(x))


class PaliGemmaAttention(nn.Module):
    """Gemma GQA with prefix visibility, optional soft capping and unexpanded KV."""

    def __init__(self, config: PaliGemmaConfig, index: int):
        super().__init__()
        text = config.text_config
        self.heads = text.num_attention_heads
        self.kv_heads = text.num_key_value_heads
        self.width = text.head_dim
        self.groups = self.heads // self.kv_heads
        self.scale = (text.query_pre_attn_scalar if text.second_generation else self.width) ** -0.5
        self.softcap = text.attn_logit_softcapping if text.second_generation else None
        self.tile_size = config.attention_tile_size
        self.window = text.sliding_window if config.local_answer_window and index % 2 == 0 else None
        self.dropout = text.attention_dropout
        self.backend = config.attention_backend
        self.q_proj = nn.Linear(text.hidden_size, self.heads * self.width, bias=text.attention_bias)
        self.k_proj = nn.Linear(text.hidden_size, self.kv_heads * self.width, bias=text.attention_bias)
        self.v_proj = nn.Linear(text.hidden_size, self.kv_heads * self.width, bias=text.attention_bias)
        self.o_proj = nn.Linear(self.heads * self.width, text.hidden_size, bias=text.attention_bias)

    def project(self, states: Tensor, phases):
        q = self.q_proj(states).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        k = self.k_proj(states).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        v = self.v_proj(states).unflatten(-1, (self.kv_heads, self.width)).transpose(1, 2)
        return PaliGemmaRotaryEmbedding.rotate(q, phases), PaliGemmaRotaryEmbedding.rotate(k, phases), v

    def _append(self, previous, key, value, offset):
        if previous is None:
            if offset:
                raise ValueError("Missing layer KV at a nonzero offset")
            return key, value
        expected = (key.size(0), self.kv_heads, offset, self.width)
        for name in ("key", "value"):
            x = previous.get(name)
            if x is None or x.shape != expected or x.device != key.device or x.dtype != key.dtype:
                raise ValueError(f"Invalid PaliGemma {name} snapshot")
        return torch.cat((previous["key"], key), 2), torch.cat((previous["value"], value), 2)

    def _score_tile(self, query, key, value, visible):
        """Evaluate a contiguous group of queries against all visible keys.

        As in Gemma 2, the soft cap precedes masking and normalization.
        Each row owns a complete denominator. Query slicing therefore needs
        no inter-tile reduction and never approximates attention weights.
        See https://arxiv.org/abs/2408.00118 for attention soft capping.
        """
        scores = (query @ key.transpose(-2, -1)) * self.scale
        if self.softcap is not None:
            scores = (scores / self.softcap).tanh() * self.softcap
        if visible is not None:
            scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        if visible is not None:
            probabilities = probabilities.masked_fill(~visible, 0.)
        weights = F.dropout(probabilities, p=self.dropout, training=self.training)
        return weights @ value, probabilities

    def _tiled_attention(self, query, key, value, visible):
        """Limit live score tensors to [batch, heads, tile, key_length].

        Avoid retaining probabilities for each tile during training by
        recomputing them in backward. Keep the mask broadcastable for a
        wholly bidirectional prompt. A private suffix may instead require
        different key visibility for every query row.
        """
        def recompute(q, k, v, mask):
            return self._score_tile(q, k, v, mask)[0]

        chunks = []
        for start in range(0, query.size(2), self.tile_size):
            span = slice(start, start + self.tile_size)
            local = query[:, :, span]
            mask = visible
            if mask is not None and mask.size(-2) != 1:
                mask = mask[:, :, span]
            if self.training and torch.is_grad_enabled():
                output = checkpoint(recompute, local, key, value, mask, use_reentrant=False)
            else:
                output = recompute(local, key, value, mask)
            chunks.append(output)
        return torch.cat(chunks, dim=2)

    def _attend(self, query, key, value, visible, output_attentions):
        # Never store expanded GQA tensors in the request snapshot.
        if self.groups != 1:
            key = key.repeat_interleave(self.groups, dim=1)
            value = value.repeat_interleave(self.groups, dim=1)
        dropout = self.dropout if self.training else 0.
        if self.backend == "sdpa" and self.softcap is None and not output_attentions:
            result = F.scaled_dot_product_attention(
                query, key, value, attn_mask=visible, dropout_p=dropout, scale=self.scale,
            )
            return result, None

        if self.tile_size and query.size(2) > self.tile_size and not output_attentions:
            return self._tiled_attention(query, key, value, visible), None
        mixed, weights = self._score_tile(query, key, value, visible)
        return mixed, weights if output_attentions else None

    def forward(
        self, states, phases, visible, previous, offset, use_cache, output_attentions,
    ):
        query, key, value = self.project(states, phases)
        key, value = self._append(previous, key, value, offset)
        mixed, probability = self._attend(query, key, value, visible, output_attentions)
        output = self.o_proj(mixed.transpose(1, 2).flatten(2))
        snapshot = {"key": key, "value": value} if use_cache else None
        return output, snapshot, probability

    def score_branches(self, states, phases, history, mask, active, tile_size, *, snapshots=None):
        """Read the finished bidirectional prefix once for all sibling continuations."""
        batch, candidates, _ = active.shape
        query, key, value = self.project(states, phases)
        if snapshots is not None:
            snapshots.append({"key": key, "value": value})
        mixed = shared_prefix_attention(
            *(x.unflatten(0, (batch, candidates)) for x in (query, key, value)),
            history["key"], history["value"], prefix_mask=mask, suffix_mask=active,
            private=history.get("private"), window_prefix=False,
            scale=self.scale, softcap=self.softcap, window=self.window, tile_size=tile_size,
        )
        return self.o_proj(mixed.flatten(0, 1).transpose(1, 2).flatten(2))


class PaliGemmaDecoderLayer(nn.Module):
    """Select the original pre-norm or Gemma 2 sandwich normalization layout.

    Gemma reference https://arxiv.org/abs/2403.08295
    Gemma 2 reference https://arxiv.org/abs/2408.00118
    """

    def __init__(self, config: PaliGemmaConfig, index: int):
        super().__init__()
        text = config.text_config
        self.second_generation = text.second_generation
        self.input_layernorm = PaliGemmaRMSNorm(text)
        self.self_attn = PaliGemmaAttention(config, index)
        self.post_attention_layernorm = PaliGemmaRMSNorm(text)
        self.mlp = PaliGemmaMLP(text)
        if self.second_generation:
            self.pre_feedforward_layernorm = PaliGemmaRMSNorm(text)
            self.post_feedforward_layernorm = PaliGemmaRMSNorm(text)

    def finish(self, states, attended):
        if self.second_generation:
            states = states + self.post_attention_layernorm(attended)
            update = self.mlp(self.pre_feedforward_layernorm(states))
            return states + self.post_feedforward_layernorm(update)
        states = states + attended
        return states + self.mlp(self.post_attention_layernorm(states))

    def forward(self, states, phases, visible, previous, offset, use_cache, output_attentions):
        update, snapshot, probabilities = self.self_attn(
            self.input_layernorm(states), phases, visible, previous, offset, use_cache, output_attentions,
        )
        return self.finish(states, update), snapshot, probabilities


class PaliGemmaTextModel(nn.Module):
    """Dense language stack over merged visual and text embeddings.

    The upstream PaliGemma wrapper builds one four-dimensional mask for
    the whole stack. Both generations use that mask by default. A native
    experiment can additionally restrict private answer history on even
    Gemma 2 layers while preserving the entire visual context.
    """

    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        text = config.text_config
        self.config = config
        self.owner = object()
        self.embed_tokens = nn.Embedding(text.vocab_size, text.hidden_size, padding_idx=text.pad_token_id)
        self.layers = nn.ModuleList(
            PaliGemmaDecoderLayer(config, index) for index in range(text.num_hidden_layers)
        )
        self.rotary_emb = PaliGemmaRotaryEmbedding(text)
        self.norm = PaliGemmaRMSNorm(text)

    def normalize_embeddings(self, inputs):
        # Cast the scale before multiplication to preserve Gemma's BF16 behavior.
        return inputs * inputs.new_tensor(self.config.text_config.hidden_size ** 0.5)

    def forward(
        self, embeddings, positions, valid, prefix, previous,
        *, use_cache=False, output_hidden_states=False, output_attentions=False,
    ):
        recompute = self.training and torch.is_grad_enabled() and self.config.gradient_checkpointing
        if recompute and (use_cache or previous is not None):
            raise ValueError("Checkpointed training requires a cache-free pass")
        states = self.normalize_embeddings(embeddings)
        phases = self.rotary_emb(positions, states.dtype)
        offset = 0 if previous is None else previous.length
        width = embeddings.size(1)
        # With a complete prompt, every query sees exactly the valid keys.
        # Avoid allocating a square dense mask for a long visual prompt.
        if torch.equal(valid, prefix):
            full_mask = valid[:, None, None, :]
        else:
            full_mask = prefix_lm_mask(valid, prefix, width)
        masks = {None: full_mask}
        history, diagnostics, snapshots = [], [], []
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                history.append(states)
            window = layer.self_attn.window
            if window not in masks:
                masks[window] = prefix_lm_mask(valid, prefix, width, window=window)
            layer_cache = None if previous is None else previous.layers[index]
            args = (states, phases, masks[window], layer_cache, offset, use_cache, output_attentions)
            if recompute:
                states, snapshot, probability = checkpoint(layer, *args, use_reentrant=False)
            else:
                states, snapshot, probability = layer(*args)
            if use_cache:
                snapshots.append(snapshot)
            if output_attentions:
                diagnostics.append(probability)
        states = self.norm(states)
        if output_hidden_states:
            history.append(states)
        kv = DecoderCache(self.owner, valid.size(1), len(states), tuple(snapshots)) if use_cache else None
        return states, kv, tuple(history), tuple(diagnostics)


class PaliGemmaCache(MultimodalCache):
    """Track original bidirectional keys separately from generated answers."""

    def __init__(self, kv, key_mask, next_position, prefix):
        super().__init__(kv, key_mask, next_position)
        if prefix.shape != key_mask.shape or prefix.dtype != torch.bool or prefix.device != key_mask.device:
            raise ValueError("Prefix visibility must match cached physical keys")
        self.prefix = prefix

    @property
    def nbytes(self):
        return super().nbytes + self.prefix.numel() * self.prefix.element_size()

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Protect the bidirectional visibility mask alongside self-attention KV."""
        super().record_stream(stream)
        self.prefix.record_stream(stream)

    def select(self, rows):
        parent = super().select(rows)
        prefix = self.prefix.index_select(0, rows.to(self.prefix.device))
        return type(self)(parent.kv, parent.key_mask, parent.next_position, prefix)

    def branch_snapshot(self, kv, key_mask, next_position, owner):
        """Keep the owner's physical prompt slots and mark every new key as causal."""
        prefix = self.prefix[owner:owner + 1]
        if kv.length > self.length:
            prefix = F.pad(prefix, (0, kv.length - self.length), value=False)
        return type(self)(kv, key_mask, next_position, prefix)


class PaliGemmaPreTrainedModel(PreTrainedModel):
    """Strict local loading for dense floating-point models and tied heads."""

    config_class = PaliGemmaConfig
    has_lm_head = False
    embedding_key = "model.language_model.embed_tokens.weight"

    @property
    def embedding(self):
        base = self.model if self.has_lm_head else self
        return base.language_model.embed_tokens

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Import current upstream keys or older nested language_model paths."""
        state = {}
        for name, value in weights.items():
            if not isinstance(value, Tensor) or value.is_meta or not value.is_floating_point():
                raise ValueError("Only materialized dense floating-point weights are supported")
            if cls.has_lm_head:
                for source, target in (
                    ("language_model.model.", "model.language_model."),
                    ("vision_tower.", "model.vision_tower."),
                    ("multi_modal_projector.", "model.multi_modal_projector."),
                    ("language_model.lm_head.", "lm_head."),
                ):
                    if name.startswith(source):
                        name = target + name[len(source):]
                        break
            if name in state:
                raise ValueError(f"Duplicate tensor after checkpoint conversion: {name}")
            state[name] = value

        tied = cls.has_lm_head and config.tie_word_embeddings
        if tied:
            embed = state.get(cls.embedding_key)
            head = state.get("lm_head.weight")
            if embed is None and head is None:
                raise ValueError("Missing shared vocabulary embedding")
            if embed is not None and head is not None and not torch.equal(embed, head):
                raise ValueError("Tied checkpoint tensors disagree")
            state[cls.embedding_key] = state["lm_head.weight"] = embed if embed is not None else head
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        if tied:
            model.lm_head.weight = model.embedding.weight
        model.to(device)
        if tied:
            model.lm_head.weight = model.embedding.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        directory = Path(directory)
        config = cls.config_class.from_pretrained(directory)
        return cls.from_state_dict(config, read_weights(checkpoint_files(directory)), device=device)

    def save_safetensors(self, directory: str | Path, *, max_shard_bytes: int | None = None):
        """Write one upstream-compatible floating-point archive or a shard index."""
        metadata = self.config.to_transformers_dict()
        metadata["architectures"] = [type(self).__name__]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


def _initialize(layer: nn.Module, deviation: float):
    """Initialize the vocabulary and affine projections without changing norm scales."""
    if isinstance(layer, (nn.Linear, nn.Conv2d, nn.Embedding)):
        nn.init.normal_(layer.weight, std=deviation)
        if isinstance(layer, nn.Embedding) and layer.padding_idx is not None:
            with torch.no_grad():
                layer.weight[layer.padding_idx].zero_()
        if getattr(layer, "bias", None) is not None:
            nn.init.zeros_(layer.bias)


def _valid_keys(ids, attention_mask, previous=None):
    """Accept a current-token mask or a verified full mask for a cached call."""
    if attention_mask is None:
        return torch.ones_like(ids, dtype=torch.bool)
    mask = attention_mask
    if (mask.ndim != 2 or mask.size(0) != len(ids) or mask.device != ids.device
            or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError("Expected a binary key mask on the input device")
    mask = mask.bool()
    if previous is not None and mask.size(1) == ids.size(1) + previous.length:
        if not torch.equal(mask[:, :previous.length], previous.key_mask):
            raise ValueError("Cannot modify cached padding")
        mask = mask[:, previous.length:]
    if mask.shape != ids.shape:
        raise ValueError("The key mask must align with input IDs")
    return mask


def _prefix_keys(ids, valid, token_type_ids):
    """Check the PrefixLM split before attention or shifted loss construction."""
    if token_type_ids is None:
        return valid.clone()
    if (token_type_ids.shape != ids.shape or token_type_ids.device != ids.device
            or not ((token_type_ids == 0) | (token_type_ids == 1)).all()):
        raise ValueError("Expected token_type_ids with 0 for prompts and 1 for answers")
    answers = token_type_ids.bool() & valid
    prefix = valid & ~answers
    if not prefix.any(1).all() or (prefix & (answers.long().cumsum(1) > 0)).any():
        raise ValueError("Each answer must follow one nonempty contiguous prompt")
    return prefix


class PaliGemmaModel(PaliGemmaPreTrainedModel):
    """Project image patches into a joint bidirectional text and image prefix.

    Supply unshifted token types for supervised or teacher-forced calls.
    Omitting token types marks the whole input as a prompt. A call with
    past_key_values always appends causal text and cannot introduce a new
    image or move the bidirectional boundary.
    """

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = PaliGemmaVisionModel(config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.language_model = PaliGemmaTextModel(config)
        self.apply(lambda layer: _initialize(layer, config.text_config.initializer_range))

    def get_image_features(self, pixel_values: Tensor) -> Tensor:
        """Compute reusable projected patch features independent of the question."""
        visual = self.vision_tower(pixel_values, pool=False)
        return self.multi_modal_projector(visual.last_hidden_state)

    def _validate_ids(self, input_ids):
        if (input_ids.ndim != 2 or not input_ids.numel()
                or input_ids.dtype not in (torch.long, torch.int32)
                or input_ids.device != self.embedding.weight.device):
            raise ValueError("Expected integer IDs [batch, time] on the model device")
        marker = input_ids == self.config.image_token_id
        if (((input_ids < 0) | (input_ids >= self.config.vocab_size)) & ~marker).any():
            raise ValueError("Text ID outside the model vocabulary")
        return marker

    def _image_counts(self, markers, prefix, valid):
        if (markers & ~prefix).any():
            raise ValueError("Image tokens must lie in valid prompt positions")
        counts = markers.sum(1)
        length = self.config.vision_config.num_image_tokens
        if (counts % length).any():
            raise ValueError("Every row must contain complete image grids")
        # The processor places every image before BOS. Reject split runs
        # even when the sum of all placeholder positions is correct.
        order = valid.long().cumsum(1)
        expected = valid & (order <= counts[:, None])
        if not torch.equal(expected, markers):
            raise ValueError("Image tokens must precede all text")
        return (counts // length).tolist()

    def _validate_pixels(self, pixels, count):
        if pixels is None:
            if count:
                raise ValueError("Missing pixels for visual placeholders")
            return
        vision = self.config.vision_config
        shape = (count, vision.num_channels, vision.image_size, vision.image_size)
        if (not count or pixels.shape != shape or not pixels.is_floating_point()
                or pixels.device != self.embedding.weight.device):
            raise ValueError("Packed image count, shape or device disagrees with the prompt")

    def _merge(self, input_ids, markers, counts, pixel_values, image_features):
        if image_features is not None and pixel_values is not None:
            raise ValueError("Pass either pixels or projected image features")
        count = sum(counts)
        if image_features is None:
            self._validate_pixels(pixel_values, count)
            if pixel_values is not None:
                image_features = self.get_image_features(pixel_values)
        # Some published tokenizers use an image marker outside the
        # vocabulary. Replace it before any access to the embedding table.
        safe_ids = input_ids.masked_fill(markers, self.config.text_config.pad_token_id)
        states = self.embedding(safe_ids)
        if image_features is not None:
            shape = (count, self.config.vision_config.num_image_tokens, states.size(-1))
            if (not count or image_features.shape != shape or image_features.device != states.device
                    or not image_features.is_floating_point()):
                raise ValueError("Expected one projected patch grid per image")
            image_features = image_features.to(states.dtype)
            selected = markers.flatten().nonzero(as_tuple=True)[0]
            states = states.flatten(0, 1).index_copy(
                0, selected, image_features.flatten(0, 1),
            ).view_as(states)
        return states, image_features

    def _validate_cache(self, cache, rows):
        if (not isinstance(cache, MultimodalCache) or cache.kv.owner is not self.language_model.owner
                or cache.kv.batch_size != rows or len(cache.kv.layers) != len(self.language_model.layers)
                or cache.key_mask.device != self.embedding.weight.device):
            raise ValueError("Snapshot belongs to a different model, batch or device")

    def inspect(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None, pixel_values: Tensor | None = None,
        image_features: Tensor | None = None, past_key_values: MultimodalCache | None = None,
        use_cache: bool = False, output_hidden_states: bool = False, output_attentions: bool = False,
    ) -> PaliGemmaOutput:
        """Inspect embeddings, positions, per-layer attention and a branchable snapshot."""
        markers = self._validate_ids(input_ids)
        past = past_key_values
        if past is not None:
            self._validate_cache(past, len(input_ids))
        valid = _valid_keys(input_ids, attention_mask, past)
        if past is None:
            if not valid.any(1).all():
                raise ValueError("A prompt cannot be empty")
            prefix = _prefix_keys(input_ids, valid, token_type_ids)
            counts = self._image_counts(markers, prefix, valid)
            states, image_features = self._merge(input_ids, markers, counts, pixel_values, image_features)
            # Positions start at one and ignore padding. A uniform shift
            # within a row preserves relative rotary distances.
            positions = valid.long().cumsum(1).masked_fill(~valid, 1)
            cursor = valid.sum(1) + 1
            visible = valid
        else:
            if pixel_values is not None or image_features is not None or markers.any():
                raise ValueError("Only text can extend a finished bidirectional prompt")
            if token_type_ids is not None:
                if token_type_ids.shape != valid.shape or not (token_type_ids[valid] == 1).all():
                    raise ValueError("Every appended token belongs to the causal answer")
            states = self.embedding(input_ids)
            visible, positions, cursor = past.extend(valid)
            original = past.prefix if isinstance(past, PaliGemmaCache) else past.key_mask
            prefix = torch.cat((original, torch.zeros_like(valid)), dim=1)

        states, kv, history, diagnostics = self.language_model(
            states, positions, visible, prefix, None if past is None else past.kv,
            use_cache=use_cache, output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        snapshot = None
        if kv is not None:
            snapshot = PaliGemmaCache(kv, visible.clone(), cursor.clone(), prefix.clone())
        return PaliGemmaOutput(states, snapshot, positions, image_features, history, diagnostics)

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        return self.inspect(input_ids, **inputs).last_hidden_state


class PaliGemmaImageMemory:
    """Projected SigLIP features for repeatedly asking questions about fixed images.

    Unlike transformer KV, these features precede all interaction with text.
    The bank holds only projected patches and a model revision. Ownership
    of the bank remains with the caller. A new revision requires encoding
    the images again, including after an optimizer or precision change.
    """

    def __init__(self, model, features: Tensor):
        self._revision = model_revision(model)
        self._features = features.detach()

    @property
    def nbytes(self) -> int:
        """Persistent tensor payload in bytes, independent of the question count."""
        return self._features.numel() * self._features.element_size()

    def __len__(self):
        return len(self._features)

    def questions(self, model, prompts, image_indices, *, device=None):
        """Prepare a prefix for every question, selecting images by row.

        Args:
            model: The original PaliGemma conditional generation model.
            prompts: Tokenized questions without BOS or visual markers.
            image_indices: Lists of image indices in prompt order. A row may
                repeat an image, reference multiple images or contain no images.
            device: Optional device assertion for the returned input tensors.

        Returns:
            Keyword arguments accepted by prefill, generate or the harness.
            No placeholder image tensors are allocated. The language stack
            always processes the full reassembled prompt on a new question.
        """
        if self._revision != model_revision(model):
            raise ValueError("Image memory belongs to a different or updated model")
        if model.training:
            raise ValueError("Image memory is for evaluation only")
        if not len(prompts) or len(prompts) != len(image_indices):
            raise ValueError("Provide one image index list per question")
        target = self._features.device
        if device is not None and torch.empty(0, device=device).device != target:
            raise ValueError("Image memory and model must use the same device")
        cfg = model.config
        rows, indices = [], []
        for prompt, group in zip(prompts, image_indices, strict=True):
            if any(type(i) is not int or not 0 <= i < len(self) for i in group):
                raise ValueError("Image index outside the prepared bank")
            if isinstance(prompt, Tensor):
                prompt = prompt.tolist()
            if any(type(t) is not int or t not in range(cfg.vocab_size) or t == cfg.image_token_id
                   for t in prompt):
                raise ValueError("Supply tokenized text without image markers")
            count = len(group) * cfg.vision_config.num_image_tokens
            rows.append([cfg.image_token_id] * count + [cfg.text_config.bos_token_id, *prompt])
            indices.extend(group)

        width = max(map(len, rows))
        ids = torch.full((len(rows), width), cfg.text_config.pad_token_id, device=target, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, row in enumerate(rows):
            ids[i, -len(row):] = torch.tensor(row, device=target)
            mask[i, -len(row):] = True
        batch = {"input_ids": ids, "attention_mask": mask, "token_type_ids": torch.zeros_like(ids)}
        if indices:
            selection = torch.tensor(indices, device=target, dtype=torch.long)
            batch["image_features"] = self._features.index_select(0, selection)
        return batch


class PaliGemmaForConditionalGeneration(PaliGemmaPreTrainedModel):
    """Train on answer tokens and generate text from complete image prompts.

    Use the processor for unshifted labels. The first answer token is
    predicted by the final prompt state. The loss never reads labels as
    bidirectional prompt tokens. The vocabulary projection stays linear,
    including for the Gemma 2 backbone, as in the upstream multimodal head.
    """

    has_lm_head = True
    bidirectional_prompt = True

    def __init__(self, config: PaliGemmaConfig):
        super().__init__(config)
        self.model = PaliGemmaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            _initialize(self.lm_head, config.text_config.initializer_range)

    def get_image_features(self, pixel_values: Tensor) -> Tensor:
        """Return scaled patch embeddings for reuse across different questions."""
        return self.model.get_image_features(pixel_values)

    @torch.no_grad()
    def prepare_images(self, pixel_values: Tensor) -> PaliGemmaImageMemory:
        """Encode each fixed image once for different downstream questions."""
        if any(m.training for m in self.modules()):
            raise ValueError("Preparing reusable image features requires eval mode")
        return PaliGemmaImageMemory(self, self.get_image_features(pixel_values))

    def forward(self, input_ids: Tensor, **inputs) -> Tensor:
        """Return logits at all physical slots. Use loss for shifted supervision."""
        return self.lm_head(self.model(input_ids, **inputs))

    def loss(
        self, input_ids: Tensor, labels: Tensor, *, token_type_ids: Tensor,
        attention_mask: Tensor | None = None, vocab_chunk_size: int | None = None,
        token_chunk_size: int = 256, **inputs,
    ) -> Tensor:
        """Predict only valid causal targets, including across internal padding gaps.

        The predecessor of each label is the previous visible token. Filtering
        before projection also avoids a vocabulary matrix for patch positions.
        """
        if (labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device
                or token_type_ids is None):
            raise ValueError("Supply aligned int64 labels and explicit token types")
        valid = _valid_keys(input_ids, attention_mask)
        prefix = _prefix_keys(input_ids, valid, token_type_ids)
        targets = valid & ~prefix & (labels != -100)
        if not targets.any():
            raise ValueError("No supervised answer tokens")
        labels = labels[targets]
        if ((labels < 0) | (labels >= self.config.vocab_size) | (labels == self.config.image_token_id)).any():
            raise ValueError("Answer labels must be ordinary vocabulary IDs")
        states = self.model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, **inputs)
        offsets = torch.arange(input_ids.size(1), device=input_ids.device)
        previous = offsets.masked_fill(~valid, -1).cummax(dim=1).values
        rows, positions = targets.nonzero(as_tuple=True)
        selected = states[rows, previous[rows, positions - 1]]
        if vocab_chunk_size is not None:
            return linear_cross_entropy(
                selected, self.lm_head.weight, labels, token_chunk_size=token_chunk_size,
                vocab_chunk_size=vocab_chunk_size,
            )
        return F.cross_entropy(self.lm_head(selected).float(), labels)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, **inputs):
        """Produce the distribution for the first generated token and a snapshot."""
        result = self.model.inspect(input_ids, use_cache=True, **inputs)
        cache = result.past_key_values
        rows = torch.arange(len(input_ids), device=input_ids.device)
        columns = torch.arange(input_ids.size(1), device=input_ids.device)
        last = columns.masked_fill(~cache.key_mask, -1).amax(1)
        return self.lm_head(result.last_hidden_state[rows, last]), cache

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: MultimodalCache, *, attention_mask: Tensor | None = None):
        """Append a causal text chunk. The source snapshot remains reusable."""
        result = self.model.inspect(tokens, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        return self.lm_head(result.last_hidden_state), result.past_key_values

    def plan_prefix(self, prompt: dict[str, Tensor], block_size: int):
        """Treat a bidirectional prompt as an indivisible cache key.

        A text block boundary inside the prompt would be unsafe. Even if a
        later question shares the same images, its tokens can affect prior
        image positions through each layer of bidirectional self-attention.
        """
        if "input_ids" not in prompt or set(prompt) - {
            "input_ids", "attention_mask", "pixel_values", "token_type_ids",
        }:
            raise ValueError("Cross-request caching requires original processed prompts")
        ids = prompt["input_ids"]
        markers = self.model._validate_ids(ids)
        valid = _valid_keys(ids, prompt.get("attention_mask"))
        prefix = _prefix_keys(ids, valid, prompt.get("token_type_ids"))
        if not valid.any(1).all() or not torch.equal(prefix, valid):
            raise ValueError("Store only complete nonempty bidirectional prompts")
        counts = self.model._image_counts(markers, prefix, valid)
        pixels = prompt.get("pixel_values")
        self.model._validate_pixels(pixels, sum(counts))
        rows, offset = [], 0
        for tokens, mask, count in zip(ids, valid, counts, strict=True):
            compact = tokens[mask]
            images = pixels[offset:offset + count] if count else None
            key = block_identity(compact.tolist(), kind="bidirectional", pixels=images)
            item = PrefixBlock(
                compact.numel(), key, "image" if count else "text", images, media_count=count,
            )
            rows.append(PrefixRow(compact, (item,)))
            offset += count
        return rows, valid

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        if cache is not None:
            raise ValueError("A PaliGemma question cannot partially match an earlier question")
        return self.model.inspect(**inputs, use_cache=True)

    def restore_prefix(self, snapshot, revision):
        """The prefix store repacks only complete bidirectional prompts."""
        if isinstance(snapshot, PaliGemmaCache):
            return snapshot
        return PaliGemmaCache(snapshot.kv, snapshot.key_mask, snapshot.next_position, snapshot.key_mask.clone())

    @torch.no_grad()
    def branch_logits(
        self, tokens: Tensor, cache: MultimodalCache, *, attention_mask: Tensor | None = None,
        tile_size: int = 128,
    ):
        """Evaluate private causal answers against the same entire bidirectional prefix."""
        return self._branches(tokens, cache, attention_mask, tile_size, retain=False)

    @torch.no_grad()
    def branch_prefill(self, tokens, cache, *, attention_mask=None, tile_size=128) -> BranchPrefill:
        """Return last valid logits and fresh KV for right-padded text answers."""
        return self._branches(tokens, cache, attention_mask, tile_size, retain=True)

    def _branches(self, tokens, cache, attention_mask, tile_size, *, retain, past=None):
        if self.training:
            raise ValueError("Shared scoring requires eval mode")
        if (tokens.ndim != 3 or not tokens.numel() or tokens.dtype not in (torch.int32, torch.long)
                or tokens.device != self.embedding.weight.device):
            raise ValueError("Expected integer answers [batch, candidates, time]")
        self.model._validate_cache(cache, len(tokens))
        if isinstance(cache, PaliGemmaCache) and not torch.equal(cache.prefix, cache.key_mask):
            raise ValueError("Use the original prompt snapshot for shared scoring")
        if ((tokens < 0) | (tokens >= self.config.vocab_size) | (tokens == self.config.image_token_id)).any():
            raise ValueError("Branches must contain text tokens")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("Invalid candidate mask")
        batch, choices, _ = tokens.shape
        # The prompt cursor already points to the next one-based RoPE position.
        # https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/paligemma/modeling_paligemma.py
        origin, histories = branch_context(cache, valid, past)
        positions = origin + valid.long().cumsum(-1) - 1
        decoder = self.model.language_model
        states = decoder.normalize_embeddings(self.embedding(tokens.flatten(0, 1)))
        phases = decoder.rotary_emb(positions.masked_fill(~valid, 1).flatten(0, 1), states.dtype)
        snapshots = [] if retain else None
        for layer, history in zip(decoder.layers, histories, strict=True):
            mixed = layer.self_attn.score_branches(
                layer.input_layernorm(states), phases, history, cache.key_mask, valid, tile_size, snapshots=snapshots,
            )
            states = layer.finish(states, mixed)
        states = decoder.norm(states)
        if retain:
            # Dense decode stores all physical keys. Local layers limit visibility only.
            return BranchPrefill.project(states, valid, self.lm_head, snapshots)
        return self.lm_head(states).unflatten(0, (batch, choices))

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, max_new_tokens: int, *, temperature: float = 0.,
        top_k: int | None = None, top_p: float = 1., eos_token_id: int | None = None,
        generator: torch.Generator | None = None, prefix_cache=None,
        namespace: str | None = None, **inputs,
    ) -> Tensor:
        """Generate causal answers while preserving the original padded prefix."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("The generation budget must be a nonnegative integer")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and (type(eos) is not int or not 0 <= eos < self.config.vocab_size
                                or eos == self.config.image_token_id):
            raise ValueError("Expected an in-vocabulary text EOS")
        modes = {module: module.training for module in self.modules()}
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
            for index in range(max_new_tokens):
                if self.config.image_token_id < self.config.vocab_size:
                    logits[:, self.config.image_token_id] = -torch.inf
                token = sample_next(logits, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if eos is not None:
                    token = token.masked_fill(finished[:, None], eos)
                    finished |= token[:, 0] == eos
                generated.append(token)
                if index + 1 == max_new_tokens or (eos is not None and finished.all()):
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(generated, 1)
        finally:
            for module, mode in modes.items():
                module.training = mode
