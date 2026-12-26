"""Hierarchical recurrent text decoder with independently addressable loop KV.

Reference equations and parameter layout
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/hrm_text/modeling_hrm_text.py
https://huggingface.co/sapientinc/HRM-Text-1B
The two stacks share neither parameters nor activations with each other.
Each stack is reused by all its own invocations. The corresponding cache
indices describe logical execution order, never the physical parameter ID.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.prefix.store import model_revision
from ....generation.utils import GenerationMixin
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from ....nn.attention.autoregressive import shared_prefix_attention
from .configuration_hrm_text import HrmTextConfig


def normalize(x: Tensor, eps: float) -> Tensor:
    """Parameter-free RMS normalization, including the final norm on each call."""
    y = x.float() if x.element_size() < 4 else x
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotary_phases(positions, width, theta, dtype, parameters=None, *, round_frequency=False):
    """Use diagonal coordinates for text and independent axes for visual patches.

    The frequency band follows YaRN's interpolation ramp.
    https://arxiv.org/abs/2309.00071
    https://github.com/Tier-Flow/LoopVL/blob/main/runtime/hrm_penguin/recurrent/hybrid_rope.py
    """
    rope = parameters or {}
    theta = rope.get("rope_theta", theta)
    device = positions.device
    with torch.autocast(device_type=device.type, enabled=False):
        bands = torch.arange(width // 2, device=device, dtype=torch.float32)
        frequency = 1. / theta ** (bands * 2 / width)
        scale = 1.
        if rope.get("rope_type") == "yarn":
            factor = rope["factor"]
            original = rope["original_max_position_embeddings"]

            def correction(rotations):
                return width * math.log(original / (2 * math.pi * rotations)) / (2 * math.log(theta))

            low = max(math.floor(correction(rope.get("beta_fast", 32))), 0)
            high = min(math.ceil(correction(rope.get("beta_slow", 1))), width - 1)
            interpolation = ((bands - low) / max(high - low, 0.001)).clamp(0, 1)
            frequency = frequency * (1 - interpolation) + frequency / factor * interpolation
            scale = rope.get("attention_factor", 1. + 0.1 * math.log(factor))
        if round_frequency:
            frequency = frequency.bfloat16().float()
        if positions.ndim == 2:
            positions = positions[None].expand(2, -1, -1)
        angles = positions.float()[..., None] * frequency
        phase = torch.cat((angles[0], angles[1]), -1)[:, None]
        return (phase.cos() * scale).to(dtype), (phase.sin() * scale).to(dtype)


def rotate(x, phases):
    left, right = x.chunk(2, -1)
    return x * phases[0] + torch.cat((-right, left), -1) * phases[1]


def binary_mask(mask, shape, device, name):
    if (mask.shape != shape or mask.device != device or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"Expected aligned binary {name}")
    return mask.bool()


def visibility(valid, prefix, rows):
    """A completed prefix is bidirectional, all subsequent positions are causal."""
    n = valid.size(1)
    cols = torch.arange(n, device=valid.device)
    allowed = cols <= cols[-rows:, None]
    if prefix is not None:
        allowed = allowed | (prefix[:, :, None] & prefix[:, None, :])
    return (allowed & valid[:, None, :])[:, None]


@dataclass(frozen=True)
class HrmTextCache(DecoderCache):
    """Keep physical columns and per-row rotary cursors separate."""

    mask: Tensor
    cursor: Tensor
    revision: tuple

    def select(self, indices):
        kv = super().select(indices)
        rows = indices.to(self.mask.device)
        return type(self)(kv.owner, kv.length, kv.batch_size, kv.layers,
                          self.mask.index_select(0, rows), self.cursor.index_select(0, rows), self.revision)


class HrmTextOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: HrmTextCache | None
    invocation_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class HrmTextMLP(nn.Module):
    """SwiGLU feed-forward sublayer shared only across visits of the same block."""

    def __init__(self, width, inner):
        super().__init__()
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, states):
        return self.down_proj(F.silu(self.gate_proj(states)) * self.up_proj(states))


class HrmTextAttention(nn.Module):
    """MHA with a learned sigmoid gate on each output channel before projection."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.num_attention_heads
        self.width = config.head_dim
        self.backend = config.attention_backend
        self.dropout = config.attention_dropout
        dim = self.heads * self.width
        self.q_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.gate_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.o_proj = nn.Linear(dim, config.hidden_size, bias=False)

    def forward(self, x, phases, mask, history, branches, use_cache, output_attentions):
        def project(layer):
            return layer(x).unflatten(-1, (self.heads, self.width)).transpose(1, 2)

        query = rotate(project(self.q_proj), phases)
        key = rotate(project(self.k_proj), phases)
        value = project(self.v_proj)
        weights = None
        if branches is not None:
            # Siblings share read-only prompt KV and never attend to one another.
            prior, suffix, tile = branches
            layout = suffix.shape[:2]
            mixed = shared_prefix_attention(
                *(t.unflatten(0, layout) for t in (query, key, value)),
                history["key"], history["value"], prefix_mask=prior,
                suffix_mask=suffix, tile_size=tile, private=history.get("private"),
            ).flatten(0, 1)
        else:
            if history is not None:
                key = torch.cat((history["key"], key), 2)
                value = torch.cat((history["value"], value), 2)
            drop = self.dropout if self.training else 0.
            if output_attentions or self.backend == "eager":
                if mask is None:
                    columns = torch.arange(key.size(2), device=x.device)
                    mask = columns <= columns[-query.size(2):, None]
                scores = query @ key.transpose(-2, -1) / math.sqrt(self.width)
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                probs = scores.float().softmax(-1).to(query.dtype).masked_fill(~mask, 0.)
                mixed = F.dropout(probs, drop, self.training) @ value
                weights = probs if output_attentions else None
            else:
                active = mask.any(-1, keepdim=True) if mask is not None else None
                mixed = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None if mask is None else mask | ~active,
                    dropout_p=drop, is_causal=mask is None and query.size(2) > 1,
                )
                if active is not None:
                    mixed = mixed.masked_fill(~active, 0.)
        gated = mixed.transpose(1, 2).flatten(2) * self.gate_proj(x).sigmoid()
        return self.o_proj(gated), (dict(key=key, value=value) if use_cache else None), weights


class HrmTextDecoderLayer(nn.Module):
    """Two pre-normalized residual updates without learned normalization gains."""

    def __init__(self, config):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.self_attn = HrmTextAttention(config)
        self.mlp = HrmTextMLP(config.hidden_size, config.intermediate_size)

    def forward(self, states, *args):
        update, snapshot, diagnostic = self.self_attn(normalize(states, self.eps), *args)
        states = states + update
        return states + self.mlp(normalize(states, self.eps)), snapshot, diagnostic


class HrmTextStack(nn.Module):
    """Apply an entire physical stack before returning control to the cycle."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(HrmTextDecoderLayer(config) for _ in range(config.num_layers_per_stack))

    def forward(self, states, phases, mask, history, branches, use_cache, output_attentions):
        snapshots, diagnostics = [], []
        recompute = self.config.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for i, layer in enumerate(self.layers):
            args = (states, phases, mask, history[i] if history else None,
                    branches, use_cache, output_attentions)
            if recompute:
                states, cached, weights = checkpoint(layer, *args, use_reentrant=False)
            else:
                states, cached, weights = layer(*args)
            if cached is not None:
                snapshots.append(cached)
            if weights is not None:
                diagnostics.append(weights)
        return normalize(states, self.config.rms_norm_eps), snapshots, diagnostics


def unpack_hrm_weights(weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """Resolve Sapient's packed projections without copying the weight storage.

    See the hrm_text conversion rules in
    https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/conversion_mapping.py
    The gate spans all heads and comes before Q, K and V. There is no
    head-wise interleaving. Reject collisions with already split weights.
    """
    rules = {
        ".attn.gqkv_proj.weight": tuple(f".self_attn.{key}_proj.weight" for key in ("gate", "q", "k", "v")),
        ".attn.o_proj.weight": (".self_attn.o_proj.weight",),
        ".mlp.gate_up_proj.weight": (".mlp.gate_proj.weight", ".mlp.up_proj.weight"),
    }
    resolved = {}
    for name, tensor in weights.items():
        parts = ((name, tensor),)
        for suffix, targets in rules.items():
            if name.endswith(suffix):
                if tensor.ndim != 2 or not tensor.size(0) or tensor.size(0) % len(targets):
                    raise ValueError(f"Invalid packed projection {name}")
                chunks = tensor.chunk(len(targets), dim=0)
                parts = zip((name.removesuffix(suffix) + key for key in targets), chunks, strict=True)
                break
        for key, part in parts:
            if key in resolved:
                raise ValueError(f"Duplicate projection {key}")
            resolved[key] = part
    return resolved


class HrmPreTrainedModel(PreTrainedModel):
    """Restore native or sharded floating weights without importing remote code."""

    config_class = HrmTextConfig

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        config = cls.config_class.from_pretrained(directory)
        weights = unpack_hrm_weights(read_weights(checkpoint_files(directory)))
        if any(not value.is_floating_point() for value in weights.values()):
            raise ValueError("Expected floating-point HRM weights")
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(weights, strict=True, assign=True)
        return model.to(device).eval()

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        save_weights(self, directory, self.config.to_dict(), max_shard_bytes=max_shard_bytes, native=True)


def initialize(module, std):
    if isinstance(module, (nn.Embedding, nn.Linear)):
        nn.init.normal_(module.weight, std=std)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


def last_valid(mask):
    return torch.arange(mask.size(1), device=mask.device).masked_fill(~mask, -1).amax(1)


def shifted_loss(states, head, labels, valid, *, vocab_chunk_size=None, token_chunk_size=256):
    """Gather the preceding visible row even if the batch contains padding holes."""
    if labels.shape != valid.shape or labels.device != valid.device or labels.dtype != torch.long:
        raise ValueError("Expected unshifted int64 labels matching the inputs")
    targets = valid & (labels != -100) & (valid.long().cumsum(1) > 1)
    if not targets.any():
        raise ValueError("No supervised next-token targets")
    rows, cols = targets.nonzero(as_tuple=True)
    prev = torch.arange(valid.size(1), device=valid.device).masked_fill(~valid, -1).cummax(1).values
    hidden = states[rows, prev[rows, cols - 1]]
    truth = labels[targets]
    if ((truth < 0) | (truth >= head.out_features)).any():
        raise ValueError("Target outside the vocabulary")
    if vocab_chunk_size is not None:
        return linear_cross_entropy(hidden, head.weight, truth, token_chunk_size=token_chunk_size,
                                    vocab_chunk_size=vocab_chunk_size)
    return F.cross_entropy(head(hidden).float(), truth)


class HrmTextModel(HrmPreTrainedModel):
    """Run the low-level state machine and the slower high-level updates."""

    def __init__(self, config):
        super().__init__(config)
        self.owner = object()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.L_module = HrmTextStack(config)
        self.H_module = HrmTextStack(config)
        self.z_L_init = nn.Parameter(torch.zeros(config.hidden_size), requires_grad=False)
        self.apply(lambda m: initialize(m, config.initializer_range))

    @property
    def embedding(self):
        return self.embed_tokens

    def recurrence(
        self, embeddings, phases, mask, *, history=None, branches=None, use_cache=False,
        output_attentions=False, output_invocations=False, anchor=None, backward_calls=None,
    ):
        """Execute each logical layer exactly once for the supplied token span.

        A low update receives L + H, then a high update receives H + L.
        L survives the cycle boundary. A multimodal caller may update the
        visual positions of H before the first L call in each cycle.
        """
        cfg = self.config
        if backward_calls is not None and (
            type(backward_calls) is not int or not 1 <= backward_calls <= len(cfg.schedule)
        ):
            raise ValueError("Invalid backward invocation count")
        if history is not None and len(history) != cfg.num_hidden_layers:
            raise ValueError("Cached depth differs from the unrolled schedule")
        if self.training and cfg.gradient_checkpointing and (history is not None or use_cache):
            raise ValueError("Disable cache for checkpointed training")
        high = embeddings * cfg.embedding_scale
        low = self.z_L_init.to(high.dtype).expand_as(high)
        snapshots, invocations, diagnostics = [], [], []
        for call, role in enumerate(cfg.schedule):
            cycle, visit = divmod(call, cfg.L_cycles + 1)
            if visit == 0 and anchor is not None:
                high = anchor(high, cycle)
            first = call * cfg.num_layers_per_stack
            previous = None if history is None else history[first:first + cfg.num_layers_per_stack]
            stack = self.L_module if role == "L" else self.H_module
            if backward_calls is None:
                active = role == "H" or visit >= cfg.L_cycles - cfg.L_bp_cycles[cycle]
            else:
                active = call >= len(cfg.schedule) - backward_calls
            context = torch.no_grad() if self.training and not active else nullcontext()
            with context:
                result, current, weights = stack(
                    high + low, phases, mask, previous, branches, use_cache, output_attentions,
                )
            if role == "L":
                low = result
            else:
                high = result
            snapshots.extend(current)
            diagnostics.extend(weights)
            if output_invocations:
                invocations.append(result)
        return high, tuple(snapshots), tuple(invocations), tuple(diagnostics)

    def inspect(
        self, input_ids, *, attention_mask=None, token_type_ids=None, past_key_values=None,
        use_cache=False, output_attentions=False, output_invocations=False, backward_calls=None,
    ):
        """Use native HRM segment IDs. One marks the initial bidirectional block."""
        cfg = self.config
        device = self.embed_tokens.weight.device
        if (input_ids.ndim != 2 or not input_ids.numel() or input_ids.device != device
                or input_ids.dtype not in (torch.long, torch.int32)
                or ((input_ids < 0) | (input_ids >= cfg.vocab_size)).any()):
            raise ValueError("Expected nonempty vocabulary IDs [batch, time] on the model device")
        batch, rows = input_ids.shape
        past = past_key_values
        revision = model_revision(self) if use_cache or past is not None else None
        if past is not None and (
            not isinstance(past, HrmTextCache) or past.owner is not self.owner or past.revision != revision
            or past.batch_size != batch or past.mask.shape != (batch, past.length)
        ):
            raise ValueError("Stale or incompatible HRM cache")
        if attention_mask is None:
            active = torch.ones_like(input_ids, dtype=torch.bool)
        elif past is not None and attention_mask.shape == (batch, past.length + rows):
            complete = binary_mask(attention_mask, attention_mask.shape, device, "attention mask")
            if not torch.equal(complete[:, :past.length], past.mask):
                raise ValueError("Historical visibility cannot change")
            active = complete[:, -rows:]
        else:
            active = binary_mask(attention_mask, input_ids.shape, device, "attention mask")
        visible = active if past is None else torch.cat((past.mask, active), 1)
        if not visible.any(1).all():
            raise ValueError("Each prompt needs a visible token")
        prefix = None
        if token_type_ids is not None:
            if past is not None or not cfg.prefix_lm:
                raise ValueError("Only complete initial prompts can declare a prefix")
            prefix = binary_mask(token_type_ids, input_ids.shape, device, "segments") & active
            if (prefix & (active & ~prefix).long().cumsum(1).bool()).any():
                raise ValueError("Prefix positions must precede causal positions")
        base = 0 if past is None else past.cursor[:, None]
        cumulative = active.long().cumsum(1) + base
        if (cumulative[:, -1] > cfg.max_position_embeddings).any():
            raise ValueError("Text sequence exceeds the position limit")
        states = self.embed_tokens(input_ids)
        phases = rotary_phases((cumulative - 1).masked_fill(~active, 0), cfg.head_dim,
                               cfg.rope_theta, states.dtype, cfg.rope_parameters)
        implicit = prefix is None and (past is None or rows == 1) and visible.all()
        mask = None if implicit else visibility(visible, prefix, rows)
        hidden, snapshots, calls, weights = self.recurrence(
            states, phases, mask, history=past.layers if past is not None else None, use_cache=use_cache,
            output_attentions=output_attentions, output_invocations=output_invocations, backward_calls=backward_calls,
        )
        cache = HrmTextCache(self.owner, visible.size(1), batch, snapshots, visible,
                             cumulative[:, -1].clone(), revision) if use_cache else None
        return HrmTextOutput(hidden, cache, calls, weights)

    def forward(self, input_ids, **options):
        return self.inspect(input_ids, **options).last_hidden_state


class HrmTextForCausalLM(GenerationMixin, HrmPreTrainedModel):
    """Expose the common generation, language training and segmented scoring API."""

    def __init__(self, config):
        super().__init__(config)
        self.model = HrmTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        initialize(self.lm_head, config.initializer_range)

    @property
    def embedding(self):
        return self.model.embed_tokens

    @property
    def output(self):
        return self.lm_head

    def encode(self, input_ids, **options):
        return self.model(input_ids, **options)

    def forward(self, input_ids, **options):
        return self.lm_head(self.encode(input_ids, **options))

    def loss(
        self, input_ids, labels=None, *, attention_mask=None, token_type_ids=None,
        vocab_chunk_size=None, token_chunk_size=256, backward_calls=None,
    ):
        hidden = self.encode(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                             backward_calls=backward_calls)
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        labels = input_ids.long() if labels is None else labels
        if token_type_ids is not None:
            labels = labels.masked_fill(token_type_ids.bool(), -100)
        return shifted_loss(hidden, self.lm_head, labels, valid, vocab_chunk_size=vocab_chunk_size,
                            token_chunk_size=token_chunk_size)

    @torch.no_grad()
    def decode_hidden(self, tokens, cache=None, *, attention_mask=None):
        """Return unprojected states to the streaming and beam-search mixins."""
        state = self.model.inspect(tokens, past_key_values=cache, attention_mask=attention_mask, use_cache=True)
        return state.last_hidden_state, state.past_key_values

    @torch.no_grad()
    def decode(self, tokens, cache=None, *, attention_mask=None):
        hidden, snapshot = self.decode_hidden(tokens, cache, attention_mask=attention_mask)
        return self.lm_head(hidden), snapshot

    @torch.no_grad()
    def prefill(self, tokens, *, chunk_size=None, attention_mask=None, token_type_ids=None):
        """Project only the last valid position. Never split a bidirectional prompt."""
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected a nonempty prompt")
        if chunk_size is None:
            chunk_size = tokens.size(1)
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("Chunk size must be positive")
        if chunk_size < tokens.size(1) and (token_type_ids is not None or attention_mask is not None):
            raise ValueError("Chunked prefill requires unpadded causal inputs")
        cache = None
        for chunk in tokens.split(chunk_size, dim=1):
            result = self.model.inspect(chunk, attention_mask=attention_mask, token_type_ids=token_type_ids,
                                        past_key_values=cache, use_cache=True)
            cache = result.past_key_values
        pos = last_valid(cache.mask[:, -chunk.size(1):])
        return self.lm_head(result.last_hidden_state[torch.arange(len(tokens), device=tokens.device), pos]), cache
