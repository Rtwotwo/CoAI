"""Shared PyTorch implementation of rotary causal decoder families.

The serialization contract follows the PyTorch family classes in
Hugging Face Transformers v4.57.3. Modules retain upstream parameter names.
The public CoAI API returns tensors, accepts unshifted labels, and uses
request-local decoder snapshots. This module has no Transformers dependency.

The implementation is organized by the forward data path:
    configuration -> position encoding -> attention -> dense or routed FFN
    -> decoder stack -> language head -> checkpoint interchange.

See docs/checkpoint_families.md for the explicit scope of supported models,
reference implementations and numerical comparison instructions.
"""

from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import ClassVar, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache_utils import DecoderCache
from ..checkpoint_utils import CheckpointReport, checkpoint_files, inspect_checkpoint, read_weights, save_weights
from ..configuration_utils import PretrainedConfig
from ..generation import GenerationMixin
from ..losses import router_load_balancing_loss
from ..modeling_utils import PreTrainedModel


# ---------------------------------------------------------------------------
# Configuration and checkpoint geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RotaryDecoderConfig(PretrainedConfig):
    """Common dimensions of the rotary decoder implementations.

    Keyword names deliberately match model config.json files. Each concrete
    family chooses its own bias, attention normalization, local window and
    expert contracts. CoAI training settings never enter this configuration.
    """

    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    initializer_range: float = 0.02
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False
    attention_dropout: float = 0.0
    attention_bias: bool = False
    mlp_bias: bool = False
    sliding_window: int | None = None
    use_sliding_window: bool = False
    max_window_layers: int = 28
    layer_types: tuple[str, ...] | None = None
    num_local_experts: int = 0
    num_experts_per_tok: int = 2
    router_jitter_noise: float = 0.0
    router_aux_loss_coef: float = 0.001
    output_router_logits: bool = False
    attention_backend: str = "eager"
    gradient_checkpointing: bool = False
    num_labels: int = 2
    classifier_dropout: float = 0.1

    normalize_qk: ClassVar[bool] = False
    force_qkv_bias: ClassVar[bool] = False
    supports_window: ClassVar[bool] = False
    per_layer_window: ClassVar[bool] = False
    sparse: ClassVar[bool] = False
    scale_embeddings: ClassVar[bool] = False

    @property
    def dim(self) -> int:
        return self.hidden_size

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    def __post_init__(self):
        if self.attention_backend not in ("eager", "sdpa", "cuda"):
            raise ValueError("Expected eager, sdpa or cuda")
        if self.attention_backend == "cuda" and self.model_type in ("deepseek_v3", "kimi_k2"):
            raise ValueError("The online CUDA backend requires matching Q/K/V head widths")
        if type(self.num_labels) is not int or self.num_labels < 1 or not 0 <= self.classifier_dropout < 1:
            raise ValueError("Invalid classifier dimensions or dropout")
        sizes = (
            self.vocab_size, self.hidden_size, self.intermediate_size,
            self.num_hidden_layers, self.num_attention_heads, self.max_position_embeddings,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Decoder dimensions must be positive integers")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError("Provide an explicit head_dim when hidden_size is indivisible")
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if self.num_key_value_heads is None:
            object.__setattr__(self, "num_key_value_heads", self.num_attention_heads)
        if type(self.head_dim) is not int or self.head_dim < 2 or self.head_dim % 2:
            raise ValueError("The rotary width must contain complete coordinate pairs")
        if (type(self.num_key_value_heads) is not int or self.num_key_value_heads < 1
                or self.num_attention_heads % self.num_key_value_heads):
            raise ValueError("Attention heads must divide into whole key/value groups")
        if self.pad_token_id is not None and not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("Padding ID outside the vocabulary")
        if self.hidden_act not in ("silu", "gelu", "gelu_new", "gelu_pytorch_tanh", "relu"):
            raise ValueError("Unsupported MLP activation")
        if not all(0 < item < math.inf for item in (self.rms_norm_eps, self.rope_theta, self.initializer_range)):
            raise ValueError("Invalid normalization, initialization or rotary scale")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("Invalid attention dropout")
        if self.mlp_bias and self.model_type != "llama":
            raise ValueError("Only this implementation of Llama supports biased MLP projections")
        if self.attention_bias and self.model_type not in ("llama", "qwen3", "deepseek_v3", "glm4", "gemma", "gemma2",
                                                          "qwen3_moe", "qwen3_5_text", "qwen3_5_moe_text"):
            raise ValueError("Unsupported configurable attention bias")
        if self.sparse:
            chunk = getattr(self, "router_token_chunk_size", None)
            if chunk is not None and (type(chunk) is not int or chunk < 1):
                raise ValueError("router_token_chunk_size must be positive or None")
            if not 1 <= self.num_experts_per_tok <= self.num_local_experts:
                raise ValueError("Invalid sparse expert count or routing budget")
            if not 0 <= self.router_jitter_noise < 1 or not 0 <= self.router_aux_loss_coef < math.inf:
                raise ValueError("Invalid sparse router settings")
        elif self.num_local_experts:
            raise ValueError("Routed experts require the Mixtral architecture")
        self._validate_windows()
        self._validate_rope()

    def _validate_windows(self) -> None:
        """Resolve Qwen's explicit block types before constructing attention modules."""
        if not self.supports_window and (self.sliding_window is not None or self.use_sliding_window):
            raise ValueError("This family does not use a sliding window")
        if self.per_layer_window and not self.use_sliding_window:
            object.__setattr__(self, "sliding_window", None)
        window = self.sliding_window
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("sliding_window must be a positive token count")
        if self.max_window_layers < 0:
            raise ValueError("max_window_layers must be nonnegative")
        if self.layer_types is None:
            modes = tuple(
                "sliding_attention" if window is not None and (
                    not self.per_layer_window or index >= self.max_window_layers
                ) else "full_attention"
                for index in range(self.layers)
            )
        else:
            modes = tuple(self.layer_types)
        if len(modes) != self.layers or set(modes) - {"full_attention", "sliding_attention"}:
            raise ValueError("Supply a valid attention type per decoder block")
        if "sliding_attention" in modes and window is None:
            raise ValueError("Sliding blocks require an enabled window")
        if not self.per_layer_window and window is not None and "full_attention" in modes:
            raise ValueError("This family uses the same window in all layers")
        object.__setattr__(self, "layer_types", modes)

    def _validate_rope(self) -> None:
        if self.rope_scaling is None:
            return
        options = self.rope_scaling
        if not isinstance(options, dict):
            raise ValueError("Expected rope_scaling settings")
        variant = options.get("rope_type", options.get("type", "default"))
        if variant not in ("default", "linear", "llama3"):
            raise ValueError(f"Unsupported rotary scaling {variant!r}")
        if variant != "default" and not 1 <= options.get("factor", 0) < math.inf:
            raise ValueError("Invalid rotary extension factor")
        if variant == "llama3":
            low = options.get("low_freq_factor", 0)
            high = options.get("high_freq_factor", 0)
            if not 0 < low < high < math.inf or options.get("original_max_position_embeddings", 0) <= 0:
                raise ValueError("Invalid low/high wavelength transition or original window")

    @classmethod
    def from_dict(cls, values: dict):
        """Read a local upstream config without dynamic classes or remote code.

        Ignore generation, provenance and tokenizer metadata. Reject model
        features that would change the computation or the storage contract.
        """
        if values.get("model_type", cls.model_type) != cls.model_type:
            raise ValueError(f"Expected a {cls.model_type} checkpoint")
        if values.get("quantization_config") or values.get("auto_map"):
            raise ValueError("Use an unquantized checkpoint without custom modeling code")
        if (not hasattr(cls, "partial_rotary_factor") and values.get("partial_rotary_factor", 1.) != 1.) or values.get("rope_parameters"):
            raise ValueError("Unsupported RoPE layout for the v4.57.3 schema")
        if values.get("pretraining_tp", 1) != 1 or values.get("attention_chunk_size"):
            raise ValueError("Unsupported checkpoint partition or attention setting")
        names = {field.name for field in fields(cls)}
        if "id2label" in values and "num_labels" not in values:
            values = {**values, "num_labels": len(values["id2label"])}
        if "classifier_dropout" in values and values["classifier_dropout"] is None:
            values = {**values, "classifier_dropout": 0.1}
        # CoAI's research decoders use shorter option names. Silently dropping
        # those would turn a tiny test model into a multi-billion parameter one.
        aliases = {"dim", "hidden_dim", "layers", "heads", "kv_heads", "patterns"} & values.keys()
        if aliases:
            raise ValueError(f"Use upstream dimension names instead of {sorted(aliases)}")
        return cls(**{key: value for key, value in values.items() if key in names})


# ---------------------------------------------------------------------------
# Normalization and rotary position encoding
# ---------------------------------------------------------------------------


class DecoderRMSNorm(nn.Module):
    """RMS normalization with a learned gain and FP32 accumulation."""

    def __init__(self, width: int, epsilon: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x: Tensor) -> Tensor:
        floating = x.float()
        scale = (floating.square().mean(-1, keepdim=True) + self.epsilon).rsqrt()
        return self.weight * (floating * scale).to(x.dtype)


class DecoderRotary(nn.Module):
    """Half-split rotary coordinates shared by all layers in a decoder call.

    The first and second halves of the head form pairs. This differs from
    an interleaved representation and keeps upstream Q and K weights intact.
    The frequency buffer is derived entirely from configuration.
    """

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__()
        width = config.head_dim
        exponent = torch.arange(0, width, 2, dtype=torch.float32) / width
        frequency = 1. / (config.rope_theta ** exponent)
        scaling = config.rope_scaling or {}
        variant = scaling.get("rope_type", scaling.get("type", "default"))
        if variant == "linear":
            frequency = frequency / scaling["factor"]
        if variant == "llama3":
            original = scaling["original_max_position_embeddings"]
            low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
            wavelength = (2 * math.pi) / frequency
            blend = ((original / wavelength - low) / (high - low)).clamp(0, 1)
            frequency = (1 - blend) * frequency / scaling["factor"] + blend * frequency
        self.register_buffer("inv_freq", frequency, persistent=False)

    def forward(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        angles = positions.float().unsqueeze(-1) * self.inv_freq.float()
        phase = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    @staticmethod
    def apply_rotation(x: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        cosine, sine = phases
        first, second = x.chunk(2, dim=-1)
        return x * cosine + torch.cat((-second, first), dim=-1) * sine


# ---------------------------------------------------------------------------
# Attention and feed-forward layers
# ---------------------------------------------------------------------------


class AttentionResult(NamedTuple):
    states: Tensor
    cache: dict[str, Tensor]
    probabilities: Tensor | None


def decoder_mask(
    query_length: int,
    key_length: int,
    device: torch.device,
    window: int | None,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Right-align the new queries with all retained keys in the current call.

    Visibility follows absolute token order even when explicit rotary
    position IDs repeat. Local attention keeps exactly window key positions,
    including the current token.
    """
    if not 0 < query_length <= key_length:
        raise ValueError("Inconsistent query and key lengths")
    keys = torch.arange(key_length, device=device)
    queries = keys[-query_length:]
    # Compare the coordinate vectors directly. A pairwise int64 distance
    # matrix costs eight times the final boolean visibility per head group.
    # https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py
    visible = keys <= queries[:, None]
    if window is not None and window < key_length:
        visible &= keys > (queries - window)[:, None]
    visible = visible[None, None]
    if attention_mask is not None:
        visible = visible & attention_mask[:, None, None, -key_length:].bool()
    return visible


class RotarySelfAttention(nn.Module):
    """Grouped-query attention with optional Q/K head norms and local visibility."""

    def __init__(self, config: RotaryDecoderConfig, index: int):
        super().__init__()
        self.head_dim = config.head_dim
        self.backend = config.attention_backend
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.query_heads // self.kv_heads
        self.scaling = getattr(config, "query_pre_attn_scalar", self.head_dim) ** -0.5
        self.softcap = getattr(config, "attn_logit_softcapping", None)
        self.dropout = config.attention_dropout
        kind = config.layer_types[index]
        self.window = config.sliding_window if kind == "sliding_attention" else None
        q_dim = self.query_heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        bias = config.force_qkv_bias or config.attention_bias
        self.q_proj = nn.Linear(config.dim, q_dim, bias=bias)
        self.k_proj = nn.Linear(config.dim, kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.dim, kv_dim, bias=bias)
        self.o_proj = nn.Linear(q_dim, config.dim, bias=config.attention_bias)
        if config.normalize_qk:
            self.q_norm = DecoderRMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = DecoderRMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def project(self, states: Tensor, phases: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Normalize Q and K before rotation. Keep V in its original basis."""
        q = self.q_proj(states).unflatten(-1, (self.query_heads, self.head_dim))
        k = self.k_proj(states).unflatten(-1, (self.kv_heads, self.head_dim))
        v = self.v_proj(states).unflatten(-1, (self.kv_heads, self.head_dim))
        q = DecoderRotary.apply_rotation(self.q_norm(q).transpose(1, 2), phases)
        k = DecoderRotary.apply_rotation(self.k_norm(k).transpose(1, 2), phases)
        return q, k, v.transpose(1, 2)

    def _append(
        self,
        k: Tensor,
        v: Tensor,
        prefix: dict[str, Tensor],
        offset: int,
    ) -> tuple[Tensor, Tensor]:
        expected = offset if self.window is None else min(offset, self.window - 1)
        shape = (k.size(0), self.kv_heads, expected, self.head_dim)
        # Under autocast, rotary phases or a learned QK norm may promote
        # K to FP32 while V stays in the linear projection's reduced dtype.
        # Validate each stream against its own projection across calls.
        for name, current in (("key", k), ("value", v)):
            previous = prefix.get(name)
            if (previous is None or previous.shape != shape or previous.dtype != current.dtype
                    or previous.device != current.device):
                raise ValueError(f"Incompatible decoder prefix for {name}")
        return torch.cat((prefix["key"], k), dim=2), torch.cat((prefix["value"], v), dim=2)

    def _snapshot(self, key: Tensor, value: Tensor) -> dict[str, Tensor]:
        """Copy the bounded tail so obsolete history cannot pin a large allocation."""
        if self.window is not None:
            start = max(0, key.size(2) - self.window + 1)
            return {"key": key[:, :, start:].clone(), "value": value[:, :, start:].clone()}
        return {"key": key, "value": value}

    def forward(
        self,
        states: Tensor,
        phases: tuple[Tensor, Tensor],
        *,
        offset: int,
        prefix: dict[str, Tensor] | None,
        attention_mask: Tensor | None,
        use_cache: bool,
        output_attentions: bool,
    ) -> AttentionResult:
        return self._read(
            *self.project(states, phases), offset=offset, prefix=prefix, attention_mask=attention_mask,
            use_cache=use_cache, output_attentions=output_attentions,
        )

    def _read(self, q, k, v, *, offset, prefix, attention_mask, use_cache,
              output_attentions, gate=None) -> AttentionResult:
        """Share causal visibility, cache validation and backends across projection layouts."""
        def finish(heads):
            features = heads.transpose(1, 2).flatten(2)
            if gate is not None:
                features = features * gate.sigmoid()
            return self.o_proj(features)

        if offset:
            if prefix is None:
                raise ValueError("Missing prefix at a nonzero decoder offset")
            k, v = self._append(k, v, prefix, offset)
        cache = self._snapshot(k, v) if use_cache else {}
        if self.backend == "cuda":
            from ..kernels import grouped_causal_attention

            if self.training or output_attentions:
                raise RuntimeError("CUDA attention requires eval mode without attention diagnostics")
            mask = None if attention_mask is None else attention_mask[:, -k.size(2):].bool()
            mixed = grouped_causal_attention(
                q, k, v, key_mask=mask, window=self.window, scale=self.scaling,
                softcap=self.softcap, backend="cuda",
            )
            return AttentionResult(finish(mixed), cache, None)
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        # The explicit path supports inspecting the normalized score matrices.
        # Keys are repeated only after taking the grouped cache snapshot.
        if self.backend == "sdpa" and not output_attentions and self.softcap is None:
            # PyTorch's non-square causal bias aligns to the upper left. A
            # cached suffix instead occupies the last rows of the full matrix.
            # Use implicit triangular visibility only for a square prefill.
            # A single appended token can see every retained key. Padding
            # and active local windows still require explicit visibility.
            # https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py
            # https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/integrations/sdpa_attention.py
            rows, columns = q.size(2), k.size(2)
            unrestricted = attention_mask is None and (self.window is None or columns <= self.window)
            implicit = unrestricted and (rows == columns or rows == 1)
            visible = None if implicit else decoder_mask(rows, columns, q.device, self.window, attention_mask)
            mixed = F.scaled_dot_product_attention(
                q, k, v, attn_mask=visible, is_causal=implicit and rows > 1,
                dropout_p=self.dropout if self.training else 0., scale=self.scaling,
            )
            return AttentionResult(finish(mixed), cache, None)
        visible = decoder_mask(q.size(2), k.size(2), q.device, self.window, attention_mask)
        scores = (q @ k.transpose(-2, -1)) * self.scaling
        if self.softcap is not None:
            scores = (scores / self.softcap).tanh() * self.softcap
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        probabilities = scores.float().softmax(-1).to(q.dtype).masked_fill(~visible, 0.)
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)
        output = probabilities @ v
        output = finish(output)
        return AttentionResult(output, cache, probabilities if output_attentions else None)


def _activate(name: str, x: Tensor) -> Tensor:
    if name == "silu":
        return F.silu(x)
    if name == "relu":
        return F.relu(x)
    if name in ("gelu_new", "gelu_pytorch_tanh"):
        return F.gelu(x, approximate="tanh")
    return F.gelu(x)


class GatedMLP(nn.Module):
    """Token-wise gated projection with the upstream gate/up/down names."""

    def __init__(self, config: RotaryDecoderConfig, *, intermediate_size: int | None = None):
        super().__init__()
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(config.dim, width, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.dim, width, bias=config.mlp_bias)
        self.down_proj = nn.Linear(width, config.dim, bias=config.mlp_bias)
        self.activation = config.hidden_act
        self.fused = config.attention_backend == "cuda" and self.activation in ("silu", "gelu_pytorch_tanh")

    def forward(self, x: Tensor) -> Tensor:
        if self.fused:
            from ..kernels import gated_activation

            mode = "silu" if self.activation == "silu" else "gelu_tanh"
            return self.down_proj(gated_activation(self.gate_proj(x), self.up_proj(x), activation=mode, backend="cuda"))
        gate = _activate(self.activation, self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))


class SparseExpert(nn.Module):
    """One Mixtral expert with the original w1/w2/w3 projection layout."""

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.activation = config.hidden_act

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(_activate(self.activation, self.w1(x)) * self.w3(x))


class SparseMoE(nn.Module):
    """Capacity-free token-choice routing and weighted expert accumulation."""

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__()
        self.active = config.num_experts_per_tok
        self.jitter = config.router_jitter_noise
        self.gate = nn.Linear(config.dim, config.num_local_experts, bias=False)
        self.experts = nn.ModuleList(SparseExpert(config) for _ in range(config.num_local_experts))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and self.jitter:
            x = x * torch.empty_like(x).uniform_(1 - self.jitter, 1 + self.jitter)
        flat = x.flatten(0, 1)
        logits = self.gate(flat)
        selected, ids = logits.float().softmax(-1).topk(self.active, dim=-1)
        weights = (selected / selected.sum(-1, keepdim=True)).to(x.dtype)
        combined = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(ids == index)
            if rows.numel():
                values = expert(flat[rows])
                combined.index_add_(0, rows, values * weights[rows, slots, None])
        return combined.view_as(x), logits


def routing_loss(
    router_logits: tuple[Tensor, ...],
    active: int,
    attention_mask: Tensor | None = None,
    *,
    token_chunk_size: int | None = None,
) -> Tensor:
    """Keep the historical top-k sum convention without a dense one-hot tensor."""
    return router_load_balancing_loss(router_logits, active, attention_mask, token_chunk_size=token_chunk_size)


class RotaryDecoderLayer(nn.Module):
    """Pre-normalized residual attention followed by a gated MLP or sparse experts."""

    def __init__(self, config: RotaryDecoderConfig, index: int):
        super().__init__()
        self.self_attn = RotarySelfAttention(config, index)
        self.input_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.sparse = config.sparse
        if config.sparse:
            self.block_sparse_moe = SparseMoE(config)
        else:
            self.mlp = GatedMLP(config)

    def forward(self, states: Tensor, phases: tuple[Tensor, Tensor], **options):
        attention = self.self_attn(self.input_layernorm(states), phases, **options)
        residual = states + attention.states
        normalized = self.post_attention_layernorm(residual)
        if self.sparse:
            update, router = self.block_sparse_moe(normalized)
        else:
            update, router = self.mlp(normalized), None
        return residual + update, attention.cache, attention.probabilities, router


# ---------------------------------------------------------------------------
# Tensor checkpoint interchange
# ---------------------------------------------------------------------------


class CheckpointDecoder(PreTrainedModel):
    """Strict import/export for unquantized PyTorch and SafeTensors weights.

    A meta-device instance validates the checkpoint geometry without creating
    a second full randomly initialized model in CPU memory. Derived rotary
    frequencies are regenerated when the assigned model is materialized.
    """

    has_lm_head: ClassVar[bool] = False

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        """Load a task-matched local checkpoint with original tensor precision."""
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory), assign_device=device)
        return cls.from_state_dict(config, weights, device=device)

    @classmethod
    def from_state_dict(cls, config: RotaryDecoderConfig, weights: dict[str, Tensor], *, device="cpu"):
        """Materialize the model and adopt a trusted mapping of named tensors.

        This method uses assign=True and may share storage with the input
        tensors. Clone the mapping first when simultaneous independent training
        of the source and imported model is required.
        """
        if not isinstance(weights, dict) or not weights:
            raise ValueError("Expected a nonempty tensor mapping")
        if not all(isinstance(w, Tensor) and w.is_floating_point() for w in weights.values()):
            raise TypeError("Only floating point state dictionaries are supported")
        state = dict(weights)
        if cls.has_lm_head and config.tie_word_embeddings:
            left, right = "model.embed_tokens.weight", "lm_head.weight"
            if left not in state and right in state:
                state[left] = state[right]
            if right not in state and left in state:
                state[right] = state[left]
            if left in state and right in state and not torch.equal(state[left], state[right]):
                raise ValueError("Tied output and input tensors disagree")
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(state, strict=True, assign=True)
        backbone = getattr(model, "model", model)
        backbone.rotary_emb = backbone.rotary_class(config)
        if cls.has_lm_head and config.tie_word_embeddings:
            model.lm_head.weight = backbone.embed_tokens.weight
        return model.to(device).eval()

    def save_safetensors(
        self, directory: str | Path, *, max_shard_bytes: int | None = None,
    ) -> None:
        """Export floating tensors in the upstream decoder namespace."""
        metadata = self.config.to_dict()
        if not self.config.per_layer_window:
            metadata.pop("layer_types", None)
        save_weights(self, directory, metadata, max_shard_bytes=max_shard_bytes)


# ---------------------------------------------------------------------------
# Decoder backbone and optional diagnostic outputs
# ---------------------------------------------------------------------------


class DecoderOutput(NamedTuple):
    """Hidden states use the same ordering as upstream output_hidden_states.

    The first entry is the embedding tensor. Later entries are layer inputs,
    followed by the final normalized representation.
    """

    last_hidden_state: Tensor
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]


class RotaryDecoderModel(CheckpointDecoder):
    """A stack of family-specific causal decoder blocks with shared rotary phases."""

    layer_class = RotaryDecoderLayer
    rotary_class = DecoderRotary
    norm_class = DecoderRMSNorm

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__(config)
        self._cache_owner = object()
        self.gradient_checkpointing = config.gradient_checkpointing
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.layers))
        self.norm = self.norm_class(config.dim, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.apply(self._initialize)

    @property
    def embedding(self) -> nn.Embedding:
        """Stable CoAI embedding accessor without registering duplicate modules."""
        return self.embed_tokens

    def _offset(self, batch: int, cache: DecoderCache | None) -> int:
        if cache is None:
            return 0
        if (cache.owner is not self._cache_owner or cache.batch_size != batch
                or cache.length < 1 or len(cache.layers) != len(self.layers)):
            raise ValueError("Cache belongs to a different model, batch or stack depth")
        return cache.length

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderOutput:
        """Run the decoder and optionally expose intermediate tensors.

        Supply exactly one of input_ids and inputs_embeds. When using a
        padded prefix, attention_mask covers the complete key history on
        every call. Position IDs describe just the current input suffix.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of token IDs and embedded states")
        if input_ids is not None:
            if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long):
                raise ValueError("Expected integer token IDs [batch,time]")
            states = self.embed_tokens(input_ids)
        else:
            states = inputs_embeds
        if states.ndim != 3 or states.size(-1) != self.config.dim or not states.numel():
            raise ValueError("Expected a nonempty batch of hidden states")
        batch, length, _ = states.shape
        offset = self._offset(batch, past_key_values)
        if attention_mask is not None:
            if attention_mask.shape != (batch, offset + length) or attention_mask.device != states.device:
                raise ValueError("The attention mask must cover both the prefix and suffix")
            if not ((attention_mask == 0) | (attention_mask == 1)).all():
                raise ValueError("Expected a binary attention mask")
        if position_ids is None:
            position_ids = torch.arange(offset, offset + length, device=states.device)[None]
        elif (position_ids.shape not in ((1, length), (batch, length))
              or position_ids.device != states.device or position_ids.dtype not in (torch.int32, torch.long)):
            raise ValueError("Expected one integer position ID per input token")
        phases = self.rotary_emb(position_ids, states.dtype)
        if self.config.scale_embeddings:
            states = states * states.new_tensor(self.config.dim ** 0.5)
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if recompute and (use_cache or past_key_values is not None):
            raise ValueError("Activation recomputation requires a cache-free training pass")
        # A recurrent family can prepare one immutable suffix layout here.
        # Pure attention families continue to use the original key mask.
        prepare = getattr(self, "prepare_recurrent_batch", None)
        recurrent = prepare(attention_mask, length) if prepare is not None else None
        history, probabilities, routers, snapshots = [], [], [], []
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                history.append(states)
            prefix = None if past_key_values is None else past_key_values.layers[index]
            options = dict(
                offset=offset,
                prefix=prefix,
                attention_mask=(recurrent if recurrent is not None and layer.layer_type == "linear_attention"
                                else attention_mask),
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            if recompute:
                from torch.utils.checkpoint import checkpoint

                states, snapshot, weights, logits = checkpoint(
                    layer, states, phases, use_reentrant=False, **options,
                )
            else:
                states, snapshot, weights, logits = layer(states, phases, **options)
            if use_cache:
                snapshots.append(snapshot)
            if output_attentions:
                probabilities.append(weights)
            if output_router_logits and logits is not None:
                routers.append(logits)
        hidden = self.norm(states)
        if output_hidden_states:
            history.append(hidden)
        cache = None
        if use_cache:
            cache = DecoderCache(self._cache_owner, offset + length, batch, tuple(snapshots))
        return DecoderOutput(hidden, cache, tuple(history), tuple(probabilities), tuple(routers))

    def forward(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
    ) -> Tensor:
        """Return final hidden representations without retaining layer diagnostics."""
        return self.inspect(
            input_ids, inputs_embeds=inputs_embeds,
            attention_mask=attention_mask, position_ids=position_ids,
        ).last_hidden_state

    @torch.no_grad()
    def decode_hidden(
        self,
        tokens: Tensor,
        cache: DecoderCache | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        """Consume a suffix and produce an independent branchable snapshot."""
        result = self.inspect(
            tokens, past_key_values=cache, use_cache=True,
            attention_mask=attention_mask, position_ids=position_ids,
        )
        return result.last_hidden_state, result.past_key_values


# ---------------------------------------------------------------------------
# Vocabulary logits, supervision and generation
# ---------------------------------------------------------------------------


class CausalOutput(NamedTuple):
    """Observable model outputs for numerical comparisons and router diagnostics."""

    logits: Tensor
    loss: Tensor | None
    aux_loss: Tensor | None
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]
    router_logits: tuple[Tensor, ...]


def next_token_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Predict column i+1 from column i using all supervised target tokens.

    Padding is excluded through the -100 label convention. A batch without
    labels contributes a connected zero so accumulation can safely continue.
    """
    if labels.shape != logits.shape[:2] or labels.dtype != torch.long:
        raise ValueError("Expected unshifted int64 labels aligned to model input")
    if logits.size(1) < 2:
        raise ValueError("Language modeling requires at least two time steps")
    scores = logits[:, :-1].float().flatten(0, 1)
    targets = labels[:, 1:].flatten()
    total = F.cross_entropy(scores, targets, ignore_index=-100, reduction="sum")
    return total / targets.ne(-100).sum().clamp_min(1)


class RotaryForCausalLM(GenerationMixin, CheckpointDecoder):
    """CoAI generation and training API with the model.* and lm_head.* key layout."""

    has_lm_head = True
    backbone_class: type[RotaryDecoderModel]

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            self._initialize(self.lm_head)

    @property
    def embedding(self) -> nn.Embedding:
        return self.model.embed_tokens

    @property
    def output(self) -> nn.Linear:
        return self.lm_head

    def encode(self, tokens: Tensor, **kwargs) -> Tensor:
        return self.model(tokens, **kwargs)

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Return full vocabulary logits at every supplied token position."""
        hidden = self.model(
            input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return self.lm_head(hidden)

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        output_router_logits: bool | None = None,
        logits_to_keep: int = 0,
    ) -> CausalOutput:
        """Expose optional tensors without changing the tensor-only forward contract.

        A positive logits_to_keep limits the vocabulary projection to a suffix.
        Label loss requires all logits. Mixtral reports the load-balancing
        objective when router output is requested, following the upstream
        training contract.
        """
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None and logits_to_keep:
            raise ValueError("Computing label loss requires the complete sequence")
        routers = self.config.output_router_logits if output_router_logits is None else output_router_logits
        result = self.model.inspect(
            input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            output_router_logits=routers,
        )
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None if labels is None else next_token_loss(logits, labels)
        auxiliary = None
        if result.router_logits:
            length = result.last_hidden_state.size(1)
            mask = None if attention_mask is None else attention_mask[:, -length:]
            auxiliary = routing_loss(
                result.router_logits, self.config.num_experts_per_tok, mask,
                token_chunk_size=self.config.router_token_chunk_size,
            )
            if loss is not None:
                loss = loss + self.config.router_aux_loss_coef * auxiliary
        return CausalOutput(
            logits, loss, auxiliary, result.past_key_values,
            result.hidden_states, result.attentions, result.router_logits,
        )

    def loss(
        self,
        tokens: Tensor,
        labels: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        output_router_logits: bool | None = None,
        loss_fn: nn.Module | None = None,
    ) -> Tensor:
        """Compute next-token loss with optional tiled projection and sparse balancing."""
        if loss_fn is not None:
            routers = self.config.output_router_logits if output_router_logits is None else output_router_logits
            result = self.model.inspect(tokens, attention_mask=attention_mask, position_ids=position_ids,
                                        output_router_logits=routers)
            loss = loss_fn.causal(result.last_hidden_state, self.lm_head, tokens if labels is None else labels)
            if result.router_logits:
                auxiliary = routing_loss(
                    result.router_logits, self.config.num_experts_per_tok, attention_mask,
                    token_chunk_size=self.config.router_token_chunk_size,
                )
                loss = loss + self.config.router_aux_loss_coef * auxiliary
            return loss
        return self.inspect(
            tokens,
            labels=tokens if labels is None else labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_router_logits=output_router_logits,
        ).loss

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None, **kwargs):
        return self.model.decode_hidden(tokens, cache, **kwargs)

    @torch.no_grad()
    def decode(
        self,
        tokens: Tensor,
        cache: DecoderCache | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        """Return logits for the appended tokens and the extended grouped KV state."""
        hidden, snapshot = self.decode_hidden(
            tokens, cache, attention_mask=attention_mask, position_ids=position_ids,
        )
        return self.lm_head(hidden), snapshot

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the actual lookup table registered in the state dictionary."""
        return self.embedding

    def get_output_embeddings(self) -> nn.Linear:
        """Return the vocabulary projection, including tied weights."""
        return self.lm_head

    def gradient_checkpointing_enable(self) -> None:
        """Recompute the residual stack during the backward pass."""
        self.model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Resume standard activation retention for training."""
        self.model.gradient_checkpointing = False

    @torch.no_grad()
    def resize_token_embeddings(
        self,
        new_size: int,
        *,
        pad_to_multiple_of: int | None = None,
        mean_resizing: bool = False,
    ) -> nn.Embedding:
        """Resize vocabulary rows while retaining old IDs and weight sharing.

        The input and output projections are replaced together. Existing
        optimizers reference the old parameter objects, so resize before
        creating an optimizer. A resize invalidates outstanding caches.

        Args:
            new_size: Minimum requested vocabulary size.
            pad_to_multiple_of: Optional alignment for the final row count.
            mean_resizing: Initialize additional rows to the old row mean.
        """
        from dataclasses import replace

        if type(new_size) is not int or new_size < 1:
            raise ValueError("Expected a positive integer vocabulary size")
        if pad_to_multiple_of is not None:
            if type(pad_to_multiple_of) is not int or pad_to_multiple_of < 1:
                raise ValueError("Invalid vocabulary alignment")
            blocks = (new_size + pad_to_multiple_of - 1) // pad_to_multiple_of
            new_size = blocks * pad_to_multiple_of
        if new_size == self.config.vocab_size:
            return self.embedding
        for token in (self.config.pad_token_id, self.config.bos_token_id, self.config.eos_token_id):
            ids = token if isinstance(token, list) else [token]
            if any(item is not None and item >= new_size for item in ids):
                raise ValueError("Resizing would remove a configured special token")
        if not isinstance(self.lm_head, nn.Linear) or not isinstance(self.embedding, nn.Embedding):
            raise TypeError("Resize the floating-point base model before adapting it")
        updated = replace(self.config, vocab_size=new_size)
        old_input = self.embedding.weight
        old_output = self.lm_head.weight
        table = nn.Embedding(
            new_size, updated.dim, padding_idx=updated.pad_token_id,
            device=old_input.device, dtype=old_input.dtype,
        )
        head = nn.Linear(
            updated.dim, new_size, bias=False,
            device=old_output.device, dtype=old_output.dtype,
        )

        def transfer(target: nn.Parameter, previous: nn.Parameter) -> None:
            keep = min(new_size, previous.size(0))
            target[:keep].copy_(previous[:keep])
            if new_size > keep:
                if mean_resizing:
                    target[keep:].copy_(previous.float().mean(0).to(previous.dtype))
                else:
                    nn.init.normal_(target[keep:], std=updated.initializer_range)
            target.requires_grad_(previous.requires_grad)

        transfer(table.weight, old_input)
        if updated.tie_word_embeddings:
            head.weight = table.weight
        else:
            transfer(head.weight, old_output)
        table.train(self.embedding.training)
        head.train(self.lm_head.training)
        self.model.embed_tokens = table
        self.lm_head = head
        self.config = updated
        self.model.config = updated
        self.model._cache_owner = object()
        return table

    @staticmethod
    def position_ids_from_mask(mask: Tensor) -> Tensor:
        """Assign zero-based positions to real tokens in a padded batch.

        Absolute cache offsets count physical slots. Logical token positions
        can differ between rows after left padding, which requires explicit
        rotary positions when generating a continuation.
        """
        if mask.ndim != 2 or not mask.numel() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected a binary [batch,time] attention mask")
        return (mask.long().cumsum(dim=1) - 1).masked_fill(~mask.bool(), 0)

    def prepare_inputs_for_generation(
        self,
        input_ids: Tensor,
        *,
        past_key_values: DecoderCache | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> dict:
        """Slice the unprocessed suffix from a *complete* prompt history.

        Supply the original prefix and all new tokens here. Use decode
        directly when the caller already owns a suffix-only token tensor.
        """
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Expected a nonempty matrix of generation inputs")
        length = self.model._offset(input_ids.size(0), past_key_values)
        if input_ids.size(1) <= length:
            raise ValueError("No unprocessed tokens follow the supplied cache")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("Generation masks must describe the complete history")
            if position_ids is None:
                position_ids = self.position_ids_from_mask(attention_mask)
        if position_ids is not None:
            if position_ids.shape not in (input_ids.shape, (1, input_ids.size(1))):
                raise ValueError("Expected complete token positions")
            position_ids = position_ids[:, length:]
        return {
            "input_ids": input_ids[:, length:],
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
            "logits_to_keep": 1,
        }

    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        *,
        chunk_size: int | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        """Build a reusable prompt snapshot and return final real-token logits.

        Query tiles bound temporary score storage. The vocabulary projection
        is evaluated once per row even when the last visible token occurs in
        an earlier tile. Cache length includes all physical padding slots.
        """
        if self.training:
            raise RuntimeError("Call eval() before prefilling a reusable prefix")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Expected prompt token IDs [batch,time]")
        batch, length = input_ids.shape
        if chunk_size is None:
            chunk_size = length
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Invalid prefill chunk size")
        if attention_mask is None:
            last = input_ids.new_full((batch,), length - 1, dtype=torch.long)
        else:
            if attention_mask.shape != input_ids.shape or not attention_mask.bool().any(-1).all():
                raise ValueError("Every prompt must have at least one visible token")
            if position_ids is None:
                position_ids = self.position_ids_from_mask(attention_mask)
            columns = torch.arange(length, device=input_ids.device)
            last = columns.expand_as(input_ids).masked_fill(~attention_mask.bool(), -1).amax(dim=1)
        if position_ids is not None and position_ids.shape not in ((1, length), input_ids.shape):
            raise ValueError("Expected a complete position row for each prompt")
        cache = None
        selected = None
        for start in range(0, length, chunk_size):
            stop = min(length, start + chunk_size)
            tiles, cache = self.decode_hidden(
                input_ids[:, start:stop],
                cache,
                attention_mask=None if attention_mask is None else attention_mask[:, :stop],
                position_ids=None if position_ids is None else position_ids[:, start:stop],
            )
            if selected is None:
                selected = tiles.new_zeros(batch, self.config.dim)
            rows = torch.where((last >= start) & (last < stop))[0]
            selected[rows] = tiles[rows, last[rows] - start]
        return self.lm_head(selected), cache

    @torch.no_grad()
    def score_continuations(
        self,
        prompts: Tensor,
        continuations: Tensor,
        *,
        prompt_mask: Tensor | None = None,
        continuation_mask: Tensor | None = None,
        chunk_size: int | None = None,
        normalize: bool = False,
    ) -> Tensor:
        """Score multiple alternatives with one prefill per prompt.

        Args:
            prompts: IDs of shape [batch,prompt_time].
            continuations: Candidate IDs [batch,choices,answer_time].
            prompt_mask: Optional visibility mask matching prompts.
            continuation_mask: Right-padded binary mask matching candidates.
            chunk_size: Maximum prefill query tile length.
            normalize: Divide by the number of real answer tokens.

        Returns:
            One conditional log probability or mean log probability per
            candidate. The first answer is scored from the last prompt
            hidden state, so the target never appears in its own history.
        """
        if continuations.ndim != 3 or not continuations.numel():
            raise ValueError("Expected nonempty [batch,choices,answer_time] IDs")
        batch, choices, length = continuations.shape
        if prompts.ndim != 2 or prompts.size(0) != batch or continuations.device != prompts.device:
            raise ValueError("Prompts and candidates need matching rows and devices")
        if continuations.dtype != torch.long:
            raise ValueError("Candidate IDs must be int64")
        if continuation_mask is None:
            continuation_mask = torch.ones_like(continuations, dtype=torch.bool)
        if (continuation_mask.shape != continuations.shape or continuation_mask.device != prompts.device
                or not ((continuation_mask == 0) | (continuation_mask == 1)).all()):
            raise ValueError("Expected a binary mask matching the candidates")
        visible = continuation_mask.bool().flatten(0, 1)
        if not visible[:, 0].all() or (visible[:, 1:] & ~visible[:, :-1]).any():
            raise ValueError("Each candidate must be nonempty with right padding only")
        answers = continuations.flatten(0, 1).masked_fill(~visible, 0)
        if ((answers < 0) | (answers >= self.config.vocab_size)).any():
            raise ValueError("Candidate IDs outside the vocabulary")
        if prompt_mask is not None:
            prompts, prompt_mask = self._align_prompts(prompts, prompt_mask)
        first, cache = self.prefill(prompts, chunk_size=chunk_size, attention_mask=prompt_mask)
        rows = torch.arange(batch, device=prompts.device).repeat_interleave(choices)
        first_scores = first.float().log_softmax(-1)
        totals = first_scores[rows, answers[:, 0]]
        if length > 1:
            extended = None
            positions = None
            if prompt_mask is not None:
                extended = torch.cat((prompt_mask.bool()[rows], visible[:, :-1]), dim=-1)
                positions = self.position_ids_from_mask(extended)[:, cache.length:]
            logits, _ = self.decode(
                answers[:, :-1], cache.select(rows),
                attention_mask=extended, position_ids=positions,
            )
            logprobs = logits.float().log_softmax(-1)
            tail = logprobs.gather(-1, answers[:, 1:, None]).squeeze(-1)
            totals = totals + tail.masked_fill(~visible[:, 1:], 0.).sum(-1)
        if normalize:
            totals = totals / visible.sum(-1)
        return totals.view(batch, choices)

    @staticmethod
    def _align_prompts(prompts: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Move each prompt's active tokens next to the first candidate.

        Windowed attention evicts physical KV slots. A padding gap after
        the last prompt token would evict useful history before the first
        candidate is consumed. Preserve relative token order, compact gaps,
        and keep the shape unchanged for shared batched prefilling.
        """
        if mask.shape != prompts.shape or mask.device != prompts.device:
            raise ValueError("Prompt masks must align with the input IDs")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected a binary prompt mask")
        valid = mask.bool()
        if not valid.any(-1).all():
            raise ValueError("Every prompt must have at least one active token")
        order = valid.to(torch.long).argsort(dim=1, stable=True)
        aligned = valid.gather(1, order)
        tokens = prompts.gather(1, order).masked_fill(~aligned, 0)
        return tokens, aligned


class RotaryForSequenceClassification(CheckpointDecoder):
    """Pool a decoder sequence for categorical, binary or regression targets.

    The final visible query summarizes its causal history. Explicit masks
    allow left and right padding with a shared end-of-text token.
    """

    backbone_class: type[RotaryDecoderModel]

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.score = nn.Linear(config.dim, config.num_labels, bias=False)
        self._initialize(self.score)

    @property
    def embedding(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Select the last real token without assuming right padding."""
        states = self.model(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
        )
        if attention_mask is None and input_ids is not None and self.config.pad_token_id is not None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if attention_mask is None:
            return self.score(states[:, -1])
        visible = attention_mask.bool()
        if not visible.any(dim=-1).all():
            raise ValueError("Cannot pool an empty sequence")
        columns = torch.arange(states.size(1), device=states.device)
        last = columns.expand_as(visible).masked_fill(~visible, -1).amax(-1)
        rows = torch.arange(states.size(0), device=states.device)
        return self.score(states[rows, last])

    def loss(self, input_ids: Tensor, labels: Tensor, **options) -> Tensor:
        """Compute a regression or classification loss from unpooled token IDs."""
        scores = self(input_ids, **options).float()
        if self.config.num_labels == 1:
            if labels.shape == scores.shape[:1]:
                labels = labels.unsqueeze(-1)
            if labels.shape != scores.shape:
                raise ValueError("Expected one regression target per input")
            return F.mse_loss(scores, labels.float())
        if labels.is_floating_point():
            if labels.shape != scores.shape:
                raise ValueError("Multi-label targets must match the classifier output")
            return F.binary_cross_entropy_with_logits(scores, labels.float())
        if labels.shape != scores.shape[:1] or labels.dtype != torch.long:
            raise ValueError("Expected one integer class per input")
        total = F.cross_entropy(scores, labels, reduction="sum", ignore_index=-100)
        return total / labels.ne(-100).sum().clamp_min(1)


class RotaryForTokenClassification(CheckpointDecoder):
    """Tag every visible token without shifting the target positions."""

    backbone_class: type[RotaryDecoderModel]

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.dim, config.num_labels)
        self._initialize(self.score)

    @property
    def embedding(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Produce [batch,time,classes] logits including padded positions."""
        states = self.model(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
        )
        return self.score(self.dropout(states))

    def loss(self, input_ids: Tensor, labels: Tensor, **options) -> Tensor:
        """Exclude ignored tokens from both the numerator and denominator."""
        if labels.shape != input_ids.shape or labels.dtype != torch.long:
            raise ValueError("Expected an integer label for every token")
        logits = self(input_ids, **options).float().flatten(0, 1)
        targets = labels.flatten()
        total = F.cross_entropy(logits, targets, reduction="sum", ignore_index=-100)
        return total / targets.ne(-100).sum().clamp_min(1)
