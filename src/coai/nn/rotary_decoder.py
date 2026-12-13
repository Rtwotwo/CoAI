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
import json
import math
from pathlib import Path
from typing import ClassVar, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache_utils import DecoderCache
from ..configuration_utils import PretrainedConfig
from ..generation import GenerationMixin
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

    normalize_qk: ClassVar[bool] = False
    force_qkv_bias: ClassVar[bool] = False
    supports_window: ClassVar[bool] = False
    per_layer_window: ClassVar[bool] = False
    sparse: ClassVar[bool] = False

    @property
    def dim(self) -> int:
        return self.hidden_size

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    def __post_init__(self):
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
        if self.hidden_act not in ("silu", "gelu", "gelu_new", "relu"):
            raise ValueError("Unsupported MLP activation")
        if not all(0 < item < math.inf for item in (self.rms_norm_eps, self.rope_theta, self.initializer_range)):
            raise ValueError("Invalid normalization, initialization or rotary scale")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("Invalid attention dropout")
        if self.mlp_bias and self.model_type != "llama":
            raise ValueError("Only this implementation of Llama supports biased MLP projections")
        if self.attention_bias and self.model_type not in ("llama", "qwen3", "deepseek_v3"):
            raise ValueError("Unsupported configurable attention bias")
        if self.sparse:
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
        if values.get("partial_rotary_factor", 1.) != 1. or values.get("rope_parameters"):
            raise ValueError("Unsupported RoPE layout for the v4.57.3 schema")
        if values.get("pretraining_tp", 1) != 1 or values.get("attention_chunk_size"):
            raise ValueError("Unsupported checkpoint partition or attention setting")
        names = {field.name for field in fields(cls)}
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
    distance = queries[:, None] - keys
    visible = distance >= 0
    if window is not None:
        visible &= distance < window
    visible = visible[None, None]
    if attention_mask is not None:
        visible = visible & attention_mask[:, None, None, -key_length:].bool()
    return visible


class RotarySelfAttention(nn.Module):
    """Grouped-query attention with optional Q/K head norms and local visibility."""

    def __init__(self, config: RotaryDecoderConfig, index: int):
        super().__init__()
        self.head_dim = config.head_dim
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.query_heads // self.kv_heads
        self.scaling = self.head_dim ** -0.5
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
        for name in ("key", "value"):
            previous = prefix.get(name)
            if (previous is None or previous.shape != shape or previous.dtype != k.dtype
                    or previous.device != k.device):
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
        q, k, v = self.project(states, phases)
        if offset:
            if prefix is None:
                raise ValueError("Missing prefix at a nonzero decoder offset")
            k, v = self._append(k, v, prefix, offset)
        cache = self._snapshot(k, v) if use_cache else {}
        visible = decoder_mask(q.size(2), k.size(2), q.device, self.window, attention_mask)
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        # The explicit path supports inspecting the normalized score matrices.
        # Keys are repeated only after taking the grouped cache snapshot.
        scores = (q @ k.transpose(-2, -1)) * self.scaling
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        probabilities = scores.float().softmax(-1).to(q.dtype)
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)
        output = probabilities @ v
        output = self.o_proj(output.transpose(1, 2).flatten(2))
        return AttentionResult(output, cache, probabilities if output_attentions else None)


def _activate(name: str, x: Tensor) -> Tensor:
    if name == "silu":
        return F.silu(x)
    if name == "relu":
        return F.relu(x)
    if name == "gelu_new":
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

    def forward(self, x: Tensor) -> Tensor:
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
) -> Tensor:
    """Compute load balancing over all layers, excluding padded token rows."""
    if not router_logits:
        raise ValueError("No sparse routing statistics were requested")
    logits = torch.cat(router_logits, dim=0)
    if attention_mask is not None:
        valid = attention_mask.reshape(-1).bool().repeat(len(router_logits))
        logits = logits[valid]
    if not logits.size(0):
        raise ValueError("Routing loss needs valid tokens")
    probabilities = logits.float().softmax(-1)
    chosen = probabilities.topk(active, dim=-1).indices
    counts = F.one_hot(chosen, logits.size(-1)).float().mean(dim=0)
    importance = probabilities.mean(dim=0)
    return (counts * importance).sum() * logits.size(-1)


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


def _safetensors():
    """Import the optional dependency only for upstream checkpoint I/O."""
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError("Install coai-core[weights] for SafeTensors checkpoints") from exc
    return safe_open, save_file


def checkpoint_files(directory: str | Path) -> tuple[Path, ...]:
    """Resolve one unambiguous local checkpoint and validate all shard paths.

    A native archive, a single SafeTensors file and an index are mutually
    exclusive. A stale file from a previous export must not silently win.
    """
    root = Path(directory).resolve()
    choices = ("model.pt", "model.safetensors", "model.safetensors.index.json")
    found = [root / name for name in choices if (root / name).is_file()]
    if not found:
        raise FileNotFoundError(f"No supported local tensor checkpoint at {root}")
    if len(found) != 1:
        raise ValueError("Multiple weight formats in the same directory")
    entry = found[0]
    if entry.resolve().parent != root:
        raise ValueError("Expected local weight files")
    if entry.suffix != ".json":
        return (entry,)
    weights = json.loads(entry.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing SafeTensors weight_map")
    paths = set()
    for filename in weights.values():
        if (not isinstance(filename, str) or not filename.endswith(".safetensors")
                or "/" in filename or "\\" in filename or ":" in filename or not filename):
            raise ValueError("Each shard must be a local SafeTensors filename")
        path = root / filename
        if path.resolve().parent != root or not path.is_file():
            raise ValueError("Missing or nonlocal weight shard")
        paths.add(path)
    return (entry, *sorted(paths))


def _read_weights(files: tuple[Path, ...]) -> dict[str, Tensor]:
    """Read CPU tensors, checking both directions of a sharded index mapping."""
    if files[0].suffix == ".pt":
        return torch.load(files[0], map_location="cpu", weights_only=True)
    safe_open, _ = _safetensors()
    index = None
    if files[0].suffix == ".json":
        index = json.loads(files[0].read_text(encoding="utf-8"))["weight_map"]
        files = files[1:]
    weights = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in weights:
                    raise ValueError(f"Repeated tensor {name}")
                if index is not None and index.get(name) != path.name:
                    raise ValueError(f"Incorrect shard mapping for {name}")
                weights[name] = handle.get_tensor(name)
    if index is not None and weights.keys() != index.keys():
        raise ValueError("Indexed tensors are missing from the selected shards")
    return weights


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
        weights = _read_weights(checkpoint_files(directory))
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
        backbone = model.model if cls.has_lm_head else model
        backbone.rotary_emb = backbone.rotary_class(config)
        if cls.has_lm_head and config.tie_word_embeddings:
            model.lm_head.weight = backbone.embed_tokens.weight
        return model.to(device).eval()

    def save_safetensors(
        self, directory: str | Path, *, max_shard_bytes: int | None = None,
    ) -> None:
        """Export a fresh local configuration and floating-point SafeTensors.

        Parameters
        ----------
        directory
            A dedicated output directory. Existing checkpoint files are
            preserved by rejecting collisions before the first write.
        max_shard_bytes
            Optional payload budget in bytes. Tensors never span multiple
            files. A single oversized tensor occupies a shard on its own.
            Headers add a small amount to the final size on disk.

        Notes
        -----
        The shared LM projection is represented by the embedding parameter.
        The index maps each remaining tensor to exactly one file. Only the
        current shard is copied to CPU at a time. Tokenizers are separate.
        """
        if max_shard_bytes is not None and (type(max_shard_bytes) is not int or max_shard_bytes < 1):
            raise ValueError("max_shard_bytes must be a positive integer")
        _, save_file = _safetensors()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = self.state_dict()
        if self.has_lm_head and self.config.tie_word_embeddings:
            del state["lm_head.weight"]

        # Split in state_dict order for reproducible file boundaries.
        groups = [[]]
        current_size = total_size = 0
        for name, value in state.items():
            size = value.numel() * value.element_size()
            if max_shard_bytes and groups[-1] and current_size + size > max_shard_bytes:
                groups.append([])
                current_size = 0
            groups[-1].append(name)
            current_size += size
            total_size += size

        count = len(groups)
        filenames = ["model.safetensors"] if count == 1 else [
            f"model-{number:05d}-of-{count:05d}.safetensors" for number in range(1, count + 1)
        ]
        reserved = {"model.pt", "model.safetensors", "model.safetensors.index.json", "config.json"}
        for name in sorted(reserved.union(filenames)):
            path = directory / name
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Choose a fresh export location, found {name}")
        metadata = self.config.to_dict()
        # A global Mistral window is represented by sliding_window alone.
        if not self.config.per_layer_window:
            metadata.pop("layer_types", None)
        metadata["architectures"] = [type(self).__name__]
        metadata["dtype"] = str(self.embedding.weight.dtype).split(".")[-1]
        payload = json.dumps(metadata, indent=2, allow_nan=False)

        mapping = {}
        for filename, group in zip(filenames, groups, strict=True):
            tensors = {key: state[key].detach().contiguous().cpu() for key in group}
            save_file(tensors, str(directory / filename), metadata={"format": "pt"})
            mapping.update(dict.fromkeys(group, filename))
            del tensors
        if count > 1:
            index = {"metadata": {"total_size": total_size}, "weight_map": mapping}
            (directory / "model.safetensors.index.json").write_text(
                json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
        # A partially written export has no config for the auto loader.
        (directory / "config.json").write_text(payload + "\n", encoding="utf-8")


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

    def __init__(self, config: RotaryDecoderConfig):
        super().__init__(config)
        self._cache_owner = object()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.layers))
        self.norm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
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
        history, probabilities, routers, snapshots = [], [], [], []
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                history.append(states)
            prefix = None if past_key_values is None else past_key_values.layers[index]
            states, snapshot, weights, logits = layer(
                states,
                phases,
                offset=offset,
                prefix=prefix,
                attention_mask=attention_mask,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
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
            auxiliary = routing_loss(result.router_logits, self.config.num_experts_per_tok, mask)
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
    ) -> Tensor:
        """Compute shifted causal cross entropy with optional sparse balancing."""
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


# ---------------------------------------------------------------------------
# Allocation-free preflight for large checkpoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointReport:
    """Metadata-only agreement between a local SafeTensors archive and a model."""

    parameter_count: int
    stored_tensors: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    mismatched: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        """True when tensor names and shapes agree, independently of tensor values."""
        return not (self.missing or self.unexpected or self.mismatched)


def inspect_checkpoint(
    directory: str | Path,
    model_class: type[CheckpointDecoder],
) -> CheckpointReport:
    """Compare a SafeTensors header to a model constructed on the meta device.

    No value tensors are copied to a CPU or GPU. Shared embedding parameters
    are counted once. A positive report checks the structural contract only.
    The weight loader separately verifies tensor types and tied values.
    """
    config = model_class.config_class.from_pretrained(directory)
    files = checkpoint_files(directory)
    if files[0].suffix == ".pt":
        raise ValueError("Metadata inspection requires SafeTensors")
    with torch.device("meta"):
        model = model_class(config)
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    count = sum(parameter.numel() for parameter in model.parameters())
    safe_open, _ = _safetensors()
    index = None
    if files[0].suffix == ".json":
        index = json.loads(files[0].read_text(encoding="utf-8"))["weight_map"]
        files = files[1:]
    observed = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in observed:
                    raise ValueError(f"Duplicate parameter {name}")
                if index is not None and index.get(name) != path.name:
                    raise ValueError(f"Shard index disagrees for {name}")
                observed[name] = tuple(handle.get_slice(name).get_shape())
    if index is not None and index.keys() != observed.keys():
        raise ValueError("Incomplete shard index")
    missing = expected.keys() - observed.keys()
    if config.tie_word_embeddings and model_class.has_lm_head:
        aliases = {"model.embed_tokens.weight", "lm_head.weight"}
        if aliases.intersection(observed):
            missing.difference_update(aliases)
    mismatch = {
        key for key in expected.keys() & observed.keys()
        if expected[key] != observed[key]
    }
    return CheckpointReport(
        count,
        len(observed),
        tuple(sorted(missing)),
        tuple(sorted(observed.keys() - expected.keys())),
        tuple(sorted(mismatch)),
    )
