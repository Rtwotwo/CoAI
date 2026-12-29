"""GPT-2 transformer, task heads and checkpoint conversion in native PyTorch.

The backbone keeps the original Conv1D weight orientation and the names
used by the Transformers GPT-2 implementation. Attention, feed-forward
layers, learned positions, residual paths and task losses live here.
Only generic serialization and generation utilities are shared.

Reference implementations
-------------------------
https://github.com/openai/gpt-2
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/gpt2
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache, LayerCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation import GenerationMixin
from ....modeling_utils import PreTrainedModel
from .configuration_gpt2 import GPT2Config


class GPT2Conv1D(nn.Module):
    """Affine layer with weight layout [in_features, out_features].

    GPT-2 uses the historical Conv1D name for a position-wise dense
    projection. Keeping this orientation avoids transposing pretrained
    tensors, including the square attention output projection.
    """

    def __init__(self, inputs: int, outputs: int, std: float):
        super().__init__()
        self.in_features = inputs
        self.out_features = outputs
        self.weight = nn.Parameter(torch.empty(inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(outputs))
        nn.init.normal_(self.weight, std=std)

    def forward(self, states: Tensor) -> Tensor:
        shape = (*states.shape[:-1], self.out_features)
        flat = states.reshape(-1, self.in_features)
        return torch.addmm(self.bias, flat, self.weight).reshape(shape)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class AttentionOutput(NamedTuple):
    """Projected attention result and optionally the per-head mixing weights."""

    hidden_states: Tensor
    probabilities: Tensor | None


class BlockOutput(NamedTuple):
    """Outputs of one pre-normalized GPT-2 residual block."""

    hidden_states: Tensor
    self_attention: Tensor | None
    cross_attention: Tensor | None


@dataclass(frozen=True)
class GPT2ModelOutput:
    """Backbone results in execution order.

    A hidden-state tuple contains the embedding output, inputs of subsequent
    blocks and final layer-normalized states. Attention probabilities have
    shape [batch, heads, query_length, key_length].
    """

    last_hidden_state: Tensor
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    cross_attentions: tuple[Tensor, ...]


@dataclass(frozen=True)
class GPT2CausalLMOutput:
    """Language model diagnostics and optional shifted cross entropy."""

    logits: Tensor
    loss: Tensor | None
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    cross_attentions: tuple[Tensor, ...]


class GPT2QuestionAnsweringOutput(NamedTuple):
    """Per-token scores for the two inclusive endpoints of a span."""

    start_logits: Tensor
    end_logits: Tensor


class GPT2DoubleHeadsOutput(NamedTuple):
    """Vocabulary scores per choice and one multiple-choice score per candidate."""

    logits: Tensor
    mc_logits: Tensor
    loss: Tensor | None
    mc_loss: Tensor | None


def _visibility(
    batch: int,
    queries: int,
    keys: int,
    device: torch.device,
    padding: Tensor | None,
    *,
    causal: bool,
) -> Tensor | None:
    """Build the right-aligned GPT-2 mask once per backbone invocation.

    External masks use one for a real token. They cover the entire prefix
    and the new suffix. The diagonal for a cached multi-token continuation
    starts at keys - queries. Encoder attention has no causal diagonal.
    """
    visible = None
    if padding is not None:
        if padding.shape != (batch, keys) or padding.device != device:
            raise ValueError("Expected a mask over all keys on the input device")
        if not ((padding == 0) | (padding == 1)).all():
            raise ValueError("The attention mask must be binary")
        visible = padding[:, None, None, :].bool()
    if causal:
        if queries > keys:
            raise ValueError("A causal key sequence cannot be shorter than its query suffix")
        key = torch.arange(keys, device=device)
        triangle = key[None, :] <= key[-queries:, None]
        visible = triangle[None, None] if visible is None else visible & triangle
    return visible


def _token_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Compute the active-token mean with a connected zero for ignored batches."""
    if labels.dtype != torch.long or labels.shape != logits.shape[:-1]:
        raise ValueError("Labels must be aligned int64 token IDs")
    scores = logits.float().reshape(-1, logits.size(-1))
    targets = labels.reshape(-1)
    loss = F.cross_entropy(scores, targets, ignore_index=-100, reduction="sum")
    return loss / targets.ne(-100).sum().clamp_min(1)


def _causal_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Align the prediction at t with the observed token at t + 1 exactly once."""
    if logits.shape[:-1] != labels.shape or labels.size(-1) < 2:
        raise ValueError("Expected at least two aligned tokens for next-token loss")
    return _token_loss(logits[..., :-1, :], labels[..., 1:])


class GPT2Attention(nn.Module):
    """Multi-head self-attention or conditional cross-attention.

    The self-attention projection packs Q, K and V in that order. A cross
    block instead projects the decoder queries separately and reads a
    two-way packed key/value projection from the encoder. Cross keys are
    recomputed when conditioning is supplied to keep request state local.
    """

    def __init__(self, config: GPT2Config, layer_idx: int = 0, *, is_cross_attention: bool = False):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.width = config.dim
        self.is_cross_attention = is_cross_attention
        self.backend = config.attention_backend
        self.upcast = config.reorder_and_upcast_attn
        self.scale = self.head_dim ** -0.5 if config.scale_attn_weights else 1.
        if config.scale_attn_by_inverse_layer_idx:
            self.scale /= layer_idx + 1
        if is_cross_attention:
            self.q_attn = GPT2Conv1D(config.dim, config.dim, config.initializer_range)
        packed = (2 if is_cross_attention else 3) * config.dim
        self.c_attn = GPT2Conv1D(config.dim, packed, config.initializer_range)
        std = config.initializer_range / math.sqrt(2 * config.layers)
        self.c_proj = GPT2Conv1D(config.dim, config.dim, std)
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _split(self, projected: Tensor) -> Tensor:
        """Convert [batch,time,hidden] to [batch,heads,time,head_dim]."""
        return projected.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def _project(self, hidden: Tensor, encoder: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        if self.is_cross_attention:
            if encoder is None:
                raise ValueError("Cross-attention requires encoder hidden states")
            query = self.q_attn(hidden)
            key, value = self.c_attn(encoder).split(self.width, dim=-1)
        else:
            if encoder is not None:
                raise ValueError("Encoder inputs require a cross-attention module")
            query, key, value = self.c_attn(hidden).split(self.width, dim=-1)
        return self._split(query), self._split(key), self._split(value)

    def _extend(self, key: Tensor, value: Tensor, cache: LayerCache) -> tuple[Tensor, Tensor]:
        """Append without modifying a previously issued decoder snapshot."""
        expected = (key.size(0), self.heads, cache.offset, self.head_dim)
        if cache.offset:
            for name in ("key", "value"):
                tensor = cache.previous.get(name)
                if (tensor is None or tensor.shape != expected or tensor.dtype != key.dtype
                        or tensor.device != key.device):
                    raise ValueError(f"Invalid GPT-2 cache tensor {name}")
        return cache.append("key", key, axis=2), cache.append("value", value, axis=2)

    def _upcast_scores(self, query: Tensor, key: Tensor) -> Tensor:
        """Accumulate the complete score product in float32 under autocast."""
        batch, heads, queries, width = query.shape
        keys = key.size(2)
        with torch.autocast(device_type=query.device.type, enabled=False):
            q = query.reshape(batch * heads, queries, width).float()
            k = key.reshape(batch * heads, keys, width).float().transpose(1, 2)
            scratch = torch.empty(batch * heads, queries, keys, dtype=torch.float32, device=q.device)
            scores = torch.baddbmm(scratch, q, k, alpha=self.scale, beta=0.)
        return scores.reshape(batch, heads, queries, keys)

    def _eager(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        visible: Tensor | None,
        head_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Compute inspectable weights, respecting scaling and optional head ablation."""
        if self.upcast:
            scores = self._upcast_scores(query, key)
        else:
            scores = (query @ key.transpose(-1, -2)) * self.scale
        if visible is not None:
            scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        probabilities = scores.softmax(dim=-1).to(value.dtype)
        if visible is not None:
            # A fully padded query must never mix invisible keys.
            probabilities = probabilities.masked_fill(~visible, 0.)
        probabilities = self.attn_dropout(probabilities)
        if head_mask is not None:
            probabilities = probabilities * head_mask.to(probabilities.dtype)
        return probabilities @ value, probabilities

    def inspect(
        self,
        hidden: Tensor,
        cache: LayerCache | None = None,
        *,
        visible: Tensor | None = None,
        encoder: Tensor | None = None,
        head_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> AttentionOutput:
        """Select the fused kernel only if it preserves the requested semantics."""
        query, key, value = self._project(hidden, encoder)
        if cache is not None:
            if self.is_cross_attention:
                raise ValueError("A self-attention cache cannot hold encoder memory")
            key, value = self._extend(key, value, cache)
        if visible is None and not self.is_cross_attention:
            visible = _visibility(hidden.size(0), query.size(2), key.size(2), key.device, None, causal=True)
        if self.backend == "sdpa" and not (self.upcast or output_attentions or head_mask is not None):
            result = F.scaled_dot_product_attention(
                query, key, value, attn_mask=visible,
                dropout_p=self.attn_dropout.p if self.training else 0.,
                is_causal=False, scale=self.scale,
            )
            probabilities = None
        else:
            result, probabilities = self._eager(query, key, value, visible, head_mask)
        joined = result.transpose(1, 2).reshape(*hidden.shape)
        projected = self.resid_dropout(self.c_proj(joined))
        return AttentionOutput(projected, probabilities if output_attentions else None)

    def forward(self, hidden: Tensor, cache: LayerCache | None = None, **options) -> Tensor:
        """Return projected states for direct use in custom decoder stacks."""
        return self.inspect(hidden, cache, **options).hidden_states


class GPT2MLP(nn.Module):
    """Position-wise expansion, nonlinearity and residual projection."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.activation = config.activation_function
        self.c_fc = GPT2Conv1D(config.dim, config.hidden_dim, config.initializer_range)
        std = config.initializer_range / math.sqrt(2 * config.layers)
        self.c_proj = GPT2Conv1D(config.hidden_dim, config.dim, std)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, states: Tensor) -> Tensor:
        x = self.c_fc(states)
        if self.activation == "gelu_new":
            x = 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))
        elif self.activation == "relu":
            x = F.relu(x)
        elif self.activation == "silu":
            x = F.silu(x)
        elif self.activation == "gelu_pytorch_tanh":
            x = F.gelu(x, approximate="tanh")
        else:
            x = F.gelu(x)
        return self.dropout(self.c_proj(x))


class GPT2Block(nn.Module):
    """Pre-normalize each branch independently and preserve the residual stream."""

    def __init__(self, config: GPT2Config, layer_idx: int = 0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.attn = GPT2Attention(config, layer_idx)
        if config.add_cross_attention:
            self.ln_cross_attn = nn.LayerNorm(config.dim, eps=config.norm_eps)
            self.crossattention = GPT2Attention(config, layer_idx, is_cross_attention=True)
        self.ln_2 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.mlp = GPT2MLP(config)

    def inspect(
        self,
        hidden: Tensor,
        cache: LayerCache | None = None,
        *,
        visible: Tensor | None = None,
        encoder: Tensor | None = None,
        encoder_visible: Tensor | None = None,
        head_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> BlockOutput:
        """Run self-attention, optional cross-attention, then the MLP."""
        attention = self.attn.inspect(
            self.ln_1(hidden), cache, visible=visible,
            head_mask=head_mask, output_attentions=output_attentions,
        )
        hidden = hidden + attention.hidden_states
        cross_weights = None
        if encoder is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError("Enable add_cross_attention before supplying encoder states")
            cross = self.crossattention.inspect(
                self.ln_cross_attn(hidden), visible=encoder_visible,
                encoder=encoder, head_mask=head_mask, output_attentions=output_attentions,
            )
            hidden = hidden + cross.hidden_states
            cross_weights = cross.probabilities
        hidden = hidden + self.mlp(self.ln_2(hidden))
        return BlockOutput(hidden, attention.probabilities, cross_weights)

    def forward(self, hidden: Tensor, cache: LayerCache | None = None, **options) -> Tensor:
        """Preserve the tensor-only interface of the original CoAI block."""
        return self.inspect(hidden, cache, **options).hidden_states


class GPT2PreTrainedModel(PreTrainedModel):
    """Base for the GPT-2 backbone and all task-specific models.

    Local CoAI 0.8 archives used row-major Linear weights and a flat module
    namespace. Standard GPT-2 archives use Conv1D projections and a
    transformer prefix for the task heads. Conversion is deterministic and
    never attempts to infer a transpose from tensor sizes.
    """

    config_class = GPT2Config
    has_lm_head = False
    embedding_key = "transformer.wte.weight"
    is_backbone = False

    @classmethod
    def _upgrade_legacy(cls, state: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Translate legacy names, including square projected weights."""
        if "embedding.weight" not in state:
            return dict(state)
        prefix = "" if cls.is_backbone else "transformer."
        direct = {
            "embedding.weight": prefix + "wte.weight",
            "positions.weight": prefix + "wpe.weight",
            "norm.weight": prefix + "ln_f.weight",
            "norm.bias": prefix + "ln_f.bias",
            "output.weight": "lm_head.weight",
        }
        blocks = {
            "attention_norm": "ln_1",
            "attention.qkv": "attn.c_attn",
            "attention.projection": "attn.c_proj",
            "mlp_norm": "ln_2",
            "up": "mlp.c_fc",
            "down": "mlp.c_proj",
        }
        converted = {}
        for key, value in state.items():
            if key in direct:
                target = direct[key]
            elif key.startswith("blocks."):
                _, index, remainder = key.split(".", 2)
                layer, parameter = remainder.rsplit(".", 1)
                if layer not in blocks:
                    raise ValueError(f"Unsupported legacy GPT-2 layer {layer}")
                target = f"{prefix}h.{index}.{blocks[layer]}.{parameter}"
                if parameter == "weight" and layer not in ("attention_norm", "mlp_norm"):
                    value = value.transpose(0, 1).contiguous()
            else:
                raise ValueError(f"Unexpected legacy GPT-2 tensor {key}")
            converted[target] = value
        return converted

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Restore tied parameter identity, including after meta-device construction."""
        weights = self._upgrade_legacy(state_dict)
        tied = self.has_lm_head and self.config.tie_embeddings
        if tied:
            left, right = self.embedding_key, "lm_head.weight"
            if left in weights:
                weights.setdefault(right, weights[left])
            if right in weights:
                weights.setdefault(left, weights[right])
            if left in weights and not torch.equal(weights[left], weights[right]):
                raise ValueError("Inconsistent GPT-2 tied embeddings")
        report = super().load_state_dict(weights, strict=strict, assign=assign)
        if tied:
            self.lm_head.weight = self.transformer.wte.weight
        return report

    @classmethod
    def from_state_dict(cls, config: GPT2Config, weights: Mapping[str, Tensor], *, device="cpu"):
        """Adopt checkpoint tensors without allocating random model-sized weights.

        The incoming tensors can share storage with the model. Callers that
        keep a separately trainable copy should clone their mapping first.
        """
        if not isinstance(weights, Mapping) or not weights:
            raise ValueError("Expected a nonempty GPT-2 weight mapping")
        if not all(isinstance(t, Tensor) and t.is_floating_point() for t in weights.values()):
            raise TypeError("Expected floating-point GPT-2 parameters")
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(weights, strict=True, assign=True)
        model.to(device)
        if model.has_lm_head and config.tie_embeddings:
            model.lm_head.weight = model.transformer.wte.weight
        return model.eval()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        """Resolve an unsharded native archive or standard SafeTensors shards."""
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory))
        return cls.from_state_dict(config, weights, device=device)

    def save_safetensors(self, directory: str | Path, *, max_shard_bytes: int | None = None):
        """Write a fresh local GPT-2 directory recognized by Transformers."""
        metadata = self.config.upstream_dict()
        if type(self) is GPT2ForCausalLM:
            metadata["architectures"] = ["GPT2LMHeadModel"]
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)

    def gradient_checkpointing_enable(self) -> None:
        """Recompute blocks during backward to reduce retained activations."""
        backbone = self if self.is_backbone else self.transformer
        backbone.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Restore ordinary eager autograd for the decoder blocks."""
        backbone = self if self.is_backbone else self.transformer
        backbone.gradient_checkpointing = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding


class GPT2Model(GPT2PreTrainedModel):
    """Absolute-position token transformer with request-owned key/value states.

    All calls operate on a single rectangular batch. A padding mask controls
    key visibility, whereas position_ids control the learned embeddings.
    Supply explicit position IDs for left padding if pads should consume no
    positions. The cache tracks the number of physical tokens already seen.
    """

    is_backbone = True

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self._cache_owner = object()
        self.gradient_checkpointing = config.gradient_checkpointing
        self.wte = nn.Embedding(config.vocab_size, config.dim)
        self.wpe = nn.Embedding(config.max_positions, config.dim)
        nn.init.normal_(self.wte.weight, std=config.initializer_range)
        nn.init.normal_(self.wpe.weight, std=config.initializer_range)
        self.drop = nn.Dropout(config.embedding_dropout)
        self.h = nn.ModuleList(GPT2Block(config, index) for index in range(config.layers))
        self.ln_f = nn.LayerNorm(config.dim, eps=config.norm_eps)

    @property
    def embedding(self) -> nn.Embedding:
        return self.wte

    @property
    def positions(self) -> nn.Embedding:
        return self.wpe

    @property
    def blocks(self) -> nn.ModuleList:
        return self.h

    @property
    def norm(self) -> nn.LayerNorm:
        return self.ln_f

    def _prefix_length(self, cache: DecoderCache | None, batch: int) -> int:
        """Check ownership, depth and request geometry before computing an update."""
        if cache is None:
            return 0
        if (cache.owner is not self._cache_owner or cache.batch_size != batch
                or len(cache.layers) != self.config.layers or cache.length <= 0):
            raise ValueError("Incompatible GPT-2 cache owner, batch or depth")
        return cache.length

    def _inputs(self, input_ids: Tensor | None, inputs_embeds: Tensor | None) -> Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long):
                raise ValueError("Expected integer token IDs [batch,time]")
            inputs_embeds = self.wte(input_ids)
        if (inputs_embeds.ndim != 3 or inputs_embeds.size(-1) != self.config.dim
                or not inputs_embeds.numel() or not inputs_embeds.is_floating_point()):
            raise ValueError("Expected floating embeddings [batch,time,hidden_size]")
        return inputs_embeds

    def _embed(
        self,
        inputs: Tensor,
        offset: int,
        position_ids: Tensor | None,
        token_type_ids: Tensor | None,
    ) -> Tensor:
        """Sum token, learned position and optional vocabulary-based type embeddings."""
        batch, length = inputs.shape[:2]
        if offset + length > self.config.max_positions:
            raise ValueError("GPT-2 prefix exceeds the learned position table")
        if position_ids is None:
            position_ids = torch.arange(offset, offset + length, device=inputs.device)[None]
        elif (position_ids.shape not in ((1, length), (batch, length))
              or position_ids.dtype not in (torch.int32, torch.long)
              or position_ids.device != inputs.device):
            raise ValueError("Position IDs must match the current suffix")
        if ((position_ids < 0) | (position_ids >= self.config.max_positions)).any():
            raise ValueError("Position outside the learned position table")
        hidden = inputs + self.wpe(position_ids)
        if token_type_ids is not None:
            if token_type_ids.shape != (batch, length) or token_type_ids.dtype not in (torch.long, torch.int32):
                raise ValueError("Expected one integer type ID per new token")
            hidden = hidden + self.wte(token_type_ids)
        return self.drop(hidden)

    def _encoder_mask(
        self,
        hidden: Tensor,
        encoder: Tensor | None,
        padding: Tensor | None,
    ) -> Tensor | None:
        """Validate an optional shared source sequence for conditional decoding."""
        if encoder is None:
            if padding is not None:
                raise ValueError("An encoder mask requires encoder states")
            return None
        if not self.config.add_cross_attention:
            raise ValueError("This GPT-2 checkpoint has no cross-attention layers")
        if (encoder.ndim != 3 or encoder.size(0) != hidden.size(0) or encoder.size(-1) != self.config.dim
                or encoder.size(1) < 1 or encoder.device != hidden.device):
            raise ValueError("Expected source states [batch,source_time,hidden_size]")
        return _visibility(hidden.size(0), hidden.size(1), encoder.size(1), hidden.device, padding, causal=False)

    def _head_masks(self, mask: Tensor | None, hidden: Tensor) -> tuple:
        """Expand either one set of head gates or a distinct set per block."""
        if mask is None:
            return (None,) * len(self.h)
        if mask.shape == (self.config.heads,):
            mask = mask.expand(len(self.h), -1)
        if mask.shape != (len(self.h), self.config.heads):
            raise ValueError("Head masks must be [heads] or [layers,heads]")
        return mask.to(hidden.device)[:, None, :, None, None].unbind(0)

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        head_mask: Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> GPT2ModelOutput:
        """Run the backbone and optionally collect intermediate tensors.

        The supplied cache remains unchanged, including when a later layer
        raises. Activating gradient checkpointing during training requires
        a full, stateless sequence because the backward pass replays layers.
        """
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (use_cache or past_key_values is not None):
            raise ValueError("Training with gradient checkpointing requires cache-free inputs")
        inputs = self._inputs(input_ids, inputs_embeds)
        batch, length = inputs.shape[:2]
        offset = self._prefix_length(past_key_values, batch)
        hidden = self._embed(inputs, offset, position_ids, token_type_ids)
        visible = _visibility(batch, length, offset + length, hidden.device, attention_mask, causal=True)
        encoder_visible = self._encoder_mask(hidden, encoder_hidden_states, encoder_attention_mask)
        masks = self._head_masks(head_mask, hidden)
        history, attentions, cross, snapshots = [], [], [], []
        for index, block in enumerate(self.h):
            if output_hidden_states:
                history.append(hidden)
            cache = None
            if use_cache or past_key_values is not None:
                previous = {} if past_key_values is None else past_key_values.layers[index]
                cache = LayerCache(previous, offset)
            options = dict(
                visible=visible,
                encoder=encoder_hidden_states,
                encoder_visible=encoder_visible,
                head_mask=masks[index],
                output_attentions=output_attentions,
            )
            if recompute:
                result = checkpoint(block.inspect, hidden, use_reentrant=False, **options)
            else:
                result = block.inspect(hidden, cache, **options)
            hidden = result.hidden_states
            if output_attentions:
                attentions.append(result.self_attention)
                if result.cross_attention is not None:
                    cross.append(result.cross_attention)
            if use_cache:
                snapshots.append(cache.current)
        hidden = self.ln_f(hidden)
        if output_hidden_states:
            history.append(hidden)
        next_cache = None
        if use_cache:
            next_cache = DecoderCache(self._cache_owner, offset + length, batch, tuple(snapshots))
        return GPT2ModelOutput(hidden, next_cache, tuple(history), tuple(attentions), tuple(cross))

    def encode(self, tokens: Tensor | None = None, **kwargs) -> Tensor:
        """Return the final normalized sequence without a task projection."""
        if tokens is not None:
            if "input_ids" in kwargs:
                raise ValueError("Specify token IDs once")
            kwargs["input_ids"] = tokens
        return self.inspect(**kwargs).last_hidden_state

    def forward(self, tokens: Tensor | None = None, **kwargs) -> Tensor:
        return self.encode(tokens, **kwargs)

    @torch.no_grad()
    def decode_hidden(
        self,
        tokens: Tensor,
        cache: DecoderCache | None = None,
        **options,
    ) -> tuple[Tensor, DecoderCache]:
        """Consume only the new token IDs and return a reusable prefix snapshot."""
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, **options)
        return result.last_hidden_state, result.past_key_values


class _GPT2Task(GPT2PreTrainedModel):
    """Backbone accessors shared by GPT-2 task heads without duplicate weights."""

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.transformer = GPT2Model(config)

    @property
    def embedding(self) -> nn.Embedding:
        return self.transformer.wte

    @property
    def blocks(self) -> nn.ModuleList:
        return self.transformer.h

    @property
    def positions(self) -> nn.Embedding:
        return self.transformer.wpe

    @property
    def norm(self) -> nn.LayerNorm:
        return self.transformer.ln_f

    def encode(self, tokens: Tensor | None = None, **options) -> Tensor:
        return self.transformer.encode(tokens, **options)

    def _projection(self, outputs: int, bias: bool) -> nn.Linear:
        """Initialize task-specific projections in the same way as the decoder."""
        projection = nn.Linear(self.config.dim, outputs, bias=bias)
        nn.init.normal_(projection.weight, std=self.config.initializer_range)
        if bias:
            nn.init.zeros_(projection.bias)
        return projection


class GPT2ForCausalLM(GenerationMixin, _GPT2Task):
    """GPT-2 with a vocabulary projection and CoAI's generation protocol."""

    has_lm_head = True

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.lm_head = self._projection(config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight

    @property
    def output(self) -> nn.Linear:
        return self.lm_head

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        logits_to_keep: int = 0,
        **options,
    ) -> GPT2CausalLMOutput:
        """Expose loss, cache and layer diagnostics on demand.

        Set logits_to_keep to one during prefill when only the next token
        distribution is required. The full sequence is needed for training.
        """
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix size")
        if labels is not None and logits_to_keep:
            raise ValueError("Language modeling loss requires the entire sequence")
        result = self.transformer.inspect(input_ids, **options)
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None if labels is None else _causal_loss(logits, labels)
        return GPT2CausalLMOutput(
            logits, loss, result.past_key_values, result.hidden_states, result.attentions, result.cross_attentions,
        )

    def forward(self, tokens: Tensor | None = None, *, logits_to_keep: int = 0, **options) -> Tensor:
        """Preserve tensor-only model calls for training, generation and the harness."""
        if tokens is not None:
            if "input_ids" in options:
                raise ValueError("Specify token IDs once")
            options["input_ids"] = tokens
        return self.inspect(logits_to_keep=logits_to_keep, **options).logits

    def loss(self, tokens: Tensor, labels: Tensor | None = None, *,
             loss_fn: nn.Module | None = None, **options) -> Tensor:
        """Apply unshifted supervision, optionally projecting one vocabulary tile at a time."""
        if loss_fn is not None:
            if options.pop("logits_to_keep", 0):
                raise ValueError("Computing loss requires the complete sequence")
            states = self.transformer.inspect(tokens, **options).last_hidden_state
            return loss_fn.causal(states, self.lm_head, tokens if labels is None else labels)
        return self.inspect(tokens, labels=tokens if labels is None else labels, **options).loss

    @torch.no_grad()
    def decode_hidden(
        self,
        tokens: Tensor,
        cache: DecoderCache | None = None,
        **options,
    ) -> tuple[Tensor, DecoderCache]:
        return self.transformer.decode_hidden(tokens, cache, **options)

    @torch.no_grad()
    def decode(
        self,
        tokens: Tensor,
        cache: DecoderCache | None = None,
        **options,
    ) -> tuple[Tensor, DecoderCache]:
        """Extend a decoder branch while preserving all previous prefix snapshots."""
        hidden, snapshot = self.decode_hidden(tokens, cache, **options)
        return self.lm_head(hidden), snapshot

    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        *,
        chunk_size: int | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        """Build a prompt cache and project the last visible token of each row.

        A physical cache includes padding. When a mask is supplied, learned
        positions count visible keys unless explicitly overridden. During
        continuation, pass the extended key mask and the new token positions
        to decode. The encoder memory and mask span the same source on every
        tile. A branch must continue to use that source.

        Returns:
            Logits of shape [batch, vocab_size] and a full prompt snapshot.
            Only the selected hidden state of each row reaches the LM head.
        """
        if self.training:
            raise RuntimeError("Call eval() before building a reusable prefix")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Expected a nonempty integer [batch, time] prompt")
        batch, length = input_ids.shape
        if chunk_size is None:
            chunk_size = length
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("The prefill chunk size must be a positive integer")
        if token_type_ids is not None and token_type_ids.shape != input_ids.shape:
            raise ValueError("Expected token types aligned with the prompt")
        if position_ids is not None and position_ids.shape not in ((1, length), input_ids.shape):
            raise ValueError("Expected complete prompt position IDs")

        if attention_mask is None:
            last = torch.full((batch,), length - 1, device=input_ids.device, dtype=torch.long)
        else:
            if (attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device
                    or not attention_mask.bool().any(dim=1).all()):
                raise ValueError("Each prompt must include a visible token")
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(1) - 1).clamp_min(0)
            columns = torch.arange(length, device=input_ids.device).expand(batch, -1)
            last = columns.masked_fill(~attention_mask.bool(), -1).amax(dim=1)

        # Gather one row from the relevant tile even when right padding
        # extends over many later tiles. No full prompt logits are retained.
        cache = None
        selected = None
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            tile, cache = self.decode_hidden(
                input_ids[:, start:stop],
                cache,
                attention_mask=None if attention_mask is None else attention_mask[:, :stop],
                position_ids=None if position_ids is None else position_ids[:, start:stop],
                token_type_ids=None if token_type_ids is None else token_type_ids[:, start:stop],
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
            )
            if selected is None:
                selected = tile.new_zeros(batch, self.config.dim)
            local = (last - start).clamp(0, tile.size(1) - 1)
            current = tile[torch.arange(batch, device=input_ids.device), local]
            in_tile = (last >= start) & (last < stop)
            selected = torch.where(in_tile[:, None], current, selected)
        return self.lm_head(selected), cache


class GPT2ForSequenceClassification(_GPT2Task):
    """Classify a sequence using the rightmost non-padding token.

    A binary attention mask takes precedence over the configured padding ID.
    The explicit index calculation supports left padding, right padding and
    sequences containing gaps without assuming contiguous visible prefixes.
    """

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.score = self._projection(config.num_labels, bias=False)

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **options,
    ) -> Tensor:
        states = self.transformer(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, **options,
        )
        if attention_mask is None and input_ids is not None and self.config.pad_token_id is not None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if attention_mask is None:
            return self.score(states[:, -1])
        visible = attention_mask[:, -states.size(1):].bool()
        if not visible.any(dim=-1).all():
            raise ValueError("Sequence classification requires a visible token in every row")
        columns = torch.arange(states.size(1), device=states.device)
        final = columns.expand_as(visible).masked_fill(~visible, -1).amax(-1)
        return self.score(states[torch.arange(states.size(0), device=states.device), final])

    def loss(self, input_ids: Tensor, labels: Tensor, **options) -> Tensor:
        """Select regression, categorical or independent binary objectives."""
        scores = self(input_ids, **options).float()
        objective = self.config.problem_type
        if objective is None:
            if self.config.num_labels == 1:
                objective = "regression"
            elif labels.is_floating_point():
                objective = "multi_label_classification"
            else:
                objective = "single_label_classification"
        if objective == "single_label_classification":
            return _token_loss(scores, labels)
        if objective == "regression":
            if labels.shape == scores.shape[:1] and scores.size(1) == 1:
                labels = labels.unsqueeze(1)
            if labels.shape != scores.shape:
                raise ValueError("Regression targets must match the output dimensions")
            return F.mse_loss(scores, labels.float())
        if labels.shape != scores.shape:
            raise ValueError("Multi-label targets require one entry per class")
        return F.binary_cross_entropy_with_logits(scores, labels.float())


class GPT2ForTokenClassification(_GPT2Task):
    """Predict a class for each prefix-conditioned token."""

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = self._projection(config.num_labels, bias=True)

    def forward(self, input_ids: Tensor | None = None, **options) -> Tensor:
        hidden = self.transformer(input_ids, **options)
        return self.classifier(self.dropout(hidden))

    def loss(self, input_ids: Tensor, labels: Tensor, **options) -> Tensor:
        """Classify the current position with no next-token offset."""
        return _token_loss(self(input_ids, **options), labels)


class GPT2ForQuestionAnswering(_GPT2Task):
    """Predict start and end positions for extractive question answering."""

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.qa_outputs = self._projection(2, bias=True)

    def forward(self, input_ids: Tensor | None = None, **options) -> GPT2QuestionAnsweringOutput:
        """Return two [batch,time] tensors sharing the same decoder pass."""
        hidden = self.transformer(input_ids, **options)
        start, end = self.qa_outputs(hidden).unbind(-1)
        return GPT2QuestionAnsweringOutput(start.contiguous(), end.contiguous())

    @staticmethod
    def _endpoint(scores: Tensor, positions: Tensor) -> Tensor:
        """Ignore annotations outside the tokenized span after truncation."""
        if positions.ndim == 2 and positions.size(1) == 1:
            positions = positions.squeeze(1)
        if positions.shape != scores.shape[:1] or positions.dtype != torch.long:
            raise ValueError("Provide one integer endpoint per input")
        valid = (positions >= 0) & (positions < scores.size(1))
        return _token_loss(scores, positions.masked_fill(~valid, -100))

    def loss(self, input_ids: Tensor, start_positions: Tensor, end_positions: Tensor, **options) -> Tensor:
        """Average the independent losses for both endpoints."""
        start, end = self(input_ids, **options)
        return (self._endpoint(start, start_positions) + self._endpoint(end, end_positions)) * 0.5


class GPT2SequenceSummary(nn.Module):
    """Map a selected decoder state to a scalar answer score."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.mode = config.summary_type
        self.first_dropout = nn.Dropout(config.summary_first_dropout)
        self.summary = nn.Linear(config.dim, 1)
        nn.init.normal_(self.summary.weight, std=config.initializer_range)
        nn.init.zeros_(self.summary.bias)
        self.activation = nn.Tanh() if config.summary_activation == "tanh" else nn.Identity()
        self.last_dropout = nn.Dropout(config.summary_last_dropout)

    def forward(self, states: Tensor, index: Tensor | None = None) -> Tensor:
        """Select a state along the time axis for each independent choice."""
        if self.mode == "mean":
            pooled = states.mean(dim=-2)
        elif self.mode == "first":
            pooled = states[..., 0, :]
        elif self.mode == "last" or index is None:
            pooled = states[..., -1, :]
        else:
            if index.shape != states.shape[:-2] or index.dtype != torch.long:
                raise ValueError("Expected one int64 summary position per choice")
            if ((index < 0) | (index >= states.size(-2))).any():
                raise ValueError("Choice position outside the sequence")
            selection = index[..., None, None].expand(*index.shape, 1, states.size(-1))
            pooled = states.gather(-2, selection).squeeze(-2)
        projected = self.summary(self.first_dropout(pooled))
        return self.last_dropout(self.activation(projected)).squeeze(-1)


class GPT2DoubleHeadsModel(_GPT2Task):
    """Joint language modeling and multiple-choice ranking.

    Each option receives its own causal history. A shared transformer
    produces vocabulary logits for every position and one summary score
    for each option. Callers choose how to weight the two losses.
    """

    has_lm_head = True

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.lm_head = self._projection(config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight
        self.multiple_choice_head = GPT2SequenceSummary(config)

    def forward(
        self,
        input_ids: Tensor,
        *,
        mc_token_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        labels: Tensor | None = None,
        mc_labels: Tensor | None = None,
    ) -> GPT2DoubleHeadsOutput:
        """Run all choices as one batch and restore the option axis afterward."""
        if input_ids.ndim != 3 or not input_ids.numel():
            raise ValueError("Expected nonempty [batch,choices,time] token IDs")
        batch, choices, length = input_ids.shape
        options = {}
        for key, value in (
            ("attention_mask", attention_mask),
            ("token_type_ids", token_type_ids),
            ("position_ids", position_ids),
        ):
            if value is not None:
                if value.shape != input_ids.shape:
                    raise ValueError(f"Expected {key} to align with all choices")
                options[key] = value.reshape(batch * choices, length)
        flat = self.transformer(input_ids.reshape(batch * choices, length), **options)
        states = flat.unflatten(0, (batch, choices))
        logits = self.lm_head(states)
        scores = self.multiple_choice_head(states, mc_token_ids)
        language_loss = None if labels is None else _causal_loss(logits, labels)
        choice_loss = None if mc_labels is None else _token_loss(scores, mc_labels)
        return GPT2DoubleHeadsOutput(logits, scores, language_loss, choice_loss)

    def loss(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        mc_labels: Tensor | None = None,
        mc_weight: float = 1.,
        **options,
    ) -> Tensor:
        """Combine the requested objectives without implicit language targets."""
        if labels is None and mc_labels is None:
            raise ValueError("Provide language labels, multiple-choice labels or both")
        if not 0 <= mc_weight < math.inf:
            raise ValueError("The multiple-choice weight must be finite and nonnegative")
        result = self(input_ids, labels=labels, mc_labels=mc_labels, **options)
        if result.mc_loss is None:
            return result.loss
        ranking = mc_weight * result.mc_loss
        return ranking if result.loss is None else result.loss + ranking


# The public upstream spelling and CoAI task spelling resolve to the same class.
GPT2LMHeadModel = GPT2ForCausalLM
