"""Local Llama 4 text settings and pinned Scout and Maverick geometries.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/configuration_llama4.py
https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/raw/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json
https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/raw/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json
https://huggingface.co/unsloth/Llama-4-Scout-17B-16E/raw/62d69dc0a79bb9251fe44d1397ddf34fc23e1068/config.json
https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E/raw/764d2884ed58223ffc67f6904a32d3dc9a6267d7/config.json
"""

import math
from dataclasses import dataclass, fields

from ....configuration_utils import PretrainedConfig


def _rope_options(options: dict | None) -> dict | None:
    """Normalize Llama 3 frequency scaling, including Scout's step boundary."""
    if options is None:
        return None
    values = dict(options)
    kind = values.pop("type", "llama3")
    if values.setdefault("rope_type", kind) != "llama3":
        raise ValueError("Llama 4 supports unscaled RoPE or llama3 scaling")
    keys = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
    if any(not isinstance(values.get(k), (float, int)) or not 0 < values[k] < math.inf for k in keys):
        raise ValueError("Expected positive finite llama3 frequency parameters")
    if values["factor"] < 1 or values["low_freq_factor"] > values["high_freq_factor"]:
        raise ValueError("Invalid llama3 factor or frequency interval")
    return values


@dataclass(frozen=True)
class Llama4TextConfig(PretrainedConfig):
    """Small grouped-query decoder with independently configurable attention and MoE schedules."""

    model_type = "llama4_text"
    # Shared CoAI decoder settings. Keep the explicit per-layer mask policy on export.
    per_layer_window = True
    # Chunk masks vary by layer, but no layer evicts keys. All layers can
    # share a packed allocation even when the local window has advanced.
    separate_cache_layers = False
    scale_embeddings = False
    mlp_bias = False
    attention_backend: str = "eager"

    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 24
    intermediate_size_mlp: int = 64
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int | None = 2
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 512
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = False
    rope_theta: float = 500000.0
    rope_scaling: dict | None = None
    no_rope_layers: tuple[int, ...] | None = None
    no_rope_layer_interval: int = 4
    layer_types: tuple[str, ...] | None = None
    attention_chunk_size: int = 8
    attention_bias: bool = False
    attention_dropout: float = 0.0
    use_qk_norm: bool = True
    attn_temperature_tuning: bool = True
    attn_scale: float = 0.1
    floor_scale: int = 8192
    num_experts_per_tok: int = 1
    num_local_experts: int = 4
    moe_layers: tuple[int, ...] | None = None
    interleave_moe_layer_step: int = 1
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    router_jitter_noise: float = 0.0
    gradient_checkpointing: bool = False
    expert_backend: str = "eager"
    # Count flattened token rows in one forward, independently per stream.
    # Tune only after measuring both paths at the intended matrix sizes.
    expert_max_rows: int = 8

    def __post_init__(self):
        sizes = (
            self.vocab_size, self.hidden_size, self.intermediate_size, self.intermediate_size_mlp,
            self.num_hidden_layers, self.num_attention_heads, self.max_position_embeddings,
            self.num_local_experts, self.num_experts_per_tok, self.no_rope_layer_interval,
            self.interleave_moe_layer_step, self.attention_chunk_size, self.floor_scale,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Decoder dimensions, intervals and expert counts must be positive integers")
        kv = self.num_attention_heads if self.num_key_value_heads is None else self.num_key_value_heads
        if type(kv) is not int or kv < 1 or self.num_attention_heads % kv:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        width = self.head_dim
        if width is None:
            width, remainder = divmod(self.hidden_size, self.num_attention_heads)
            if remainder:
                raise ValueError("Specify head_dim when hidden_size is not divisible by num_attention_heads")
        if type(width) is not int or width < 2 or width % 2:
            raise ValueError("head_dim must be positive and even for adjacent rotary pairs")
        object.__setattr__(self, "num_key_value_heads", kv)
        object.__setattr__(self, "head_dim", width)
        if self.num_experts_per_tok > self.num_local_experts:
            raise ValueError("num_experts_per_tok exceeds num_local_experts")
        if type(self.expert_max_rows) is not int or self.expert_max_rows < 1:
            raise ValueError("expert_max_rows must be a positive integer")
        if self.expert_backend not in ("eager", "cuda"):
            raise ValueError("Choose the eager or cuda expert backend")
        if self.expert_backend == "cuda" and (self.num_experts_per_tok != 1 or self.hidden_act != "silu"):
            raise ValueError("CUDA expert decoding requires top-1 routing and SiLU")
        if self.attention_backend not in ("eager", "sdpa", "cuda"):
            raise ValueError("Expected eager, sdpa or cuda attention")
        if self.hidden_act not in ("silu", "gelu", "relu", "gelu_pytorch_tanh", "gelu_new"):
            raise ValueError("Unsupported Llama 4 activation")
        if not 0 <= self.attention_dropout < 1 or not math.isfinite(self.attn_scale):
            raise ValueError("Invalid attention dropout or temperature scale")
        if not all(0 < x < math.inf for x in (self.rope_theta, self.rms_norm_eps, self.initializer_range)):
            raise ValueError("Expected positive finite rotary, normalization and initialization scales")
        eos = self.eos_token_id if isinstance(self.eos_token_id, list) else [self.eos_token_id]
        for token in (self.pad_token_id, self.bos_token_id, *eos):
            if token is not None and (type(token) is not int or not 0 <= token < self.vocab_size):
                raise ValueError("Special token outside the Llama 4 text vocabulary")
        object.__setattr__(self, "rope_scaling", _rope_options(self.rope_scaling))

        # Empty no_rope_layers in the base checkpoints requests the periodic default.
        rotary = tuple(self.no_rope_layers or (
            int(i % self.no_rope_layer_interval != 0) for i in range(1, self.layers + 1)
        ))
        if len(rotary) != self.layers or any(flag not in (0, 1) for flag in rotary):
            raise ValueError("no_rope_layers needs a 1 (RoPE) or 0 (NoPE) for every layer")
        types = self.layer_types
        if types is None:
            types = tuple("chunked_attention" if flag else "full_attention" for flag in rotary)
        if len(types) != self.layers or any(t not in ("chunked_attention", "full_attention") for t in types):
            raise ValueError("layer_types needs one full_attention or chunked_attention entry per layer")
        step = self.interleave_moe_layer_step
        experts = tuple(range(step - 1, self.layers, step) if self.moe_layers is None else self.moe_layers)
        if any(type(i) is not int or not 0 <= i < self.layers for i in experts) or len(set(experts)) != len(experts):
            raise ValueError("moe_layers must contain unique zero-based decoder indices")
        object.__setattr__(self, "no_rope_layers", rotary)
        object.__setattr__(self, "layer_types", tuple(types))
        object.__setattr__(self, "moe_layers", experts)

    @property
    def dim(self) -> int:
        return self.hidden_size

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    @classmethod
    def from_dict(cls, values: dict):
        """Accept a native dictionary or the text_config mapping of a Llama 4 checkpoint."""
        data = dict(values)
        if data.get("quantization_config"):
            raise ValueError("Llama 4 text requires floating-point weights")
        if "transformers_version" in data or "architectures" in data:
            allowed = {f.name for f in fields(cls)} | {"model_type"}
            data = {k: v for k, v in data.items() if k in allowed}
        for name in ("_attn_implementation_autoset", "cache_implementation", "for_llm_compressor",
                     "torch_dtype", "dtype", "_name_or_path", "auto_map"):
            data.pop(name, None)
        return super().from_dict(data)

    def to_dict(self) -> dict:
        """Serialize normalized schedules as JSON arrays."""
        data = super().to_dict()
        # Preserve the serialized shape of pre-backend CoAI configurations,
        # including training checkpoints that validate the complete recipe.
        if self.expert_backend == "eager":
            data.pop("expert_backend")
        if self.expert_max_rows == 8:
            data.pop("expert_max_rows")
        for name in ("no_rope_layers", "moe_layers", "layer_types"):
            data[name] = list(data[name])
        return data

    def to_transformers_dict(self) -> dict:
        """Return text fields suitable for a Transformers Llama4TextConfig."""
        data = self.to_dict()
        data.pop("gradient_checkpointing")
        data.pop("expert_backend", None)
        data.pop("expert_max_rows", None)
        return data

    @classmethod
    def released(cls, size: str = "scout"):
        """Describe an Instruct model by default or select the explicit -base variant."""
        if size not in ("scout", "maverick", "scout-base", "maverick-base"):
            raise ValueError("Choose scout, maverick, scout-base or maverick-base")
        scout = size.startswith("scout")
        base = size.endswith("-base")
        scaling = None
        if scout:
            scaling = dict(
                rope_type="llama3", original_max_position_embeddings=8192,
                factor=8.0 if base else 16.0, low_freq_factor=1.0, high_freq_factor=4.0 if base else 1.0,
            )
        return cls(
            vocab_size=202048, hidden_size=5120, intermediate_size=8192, intermediate_size_mlp=16384,
            num_hidden_layers=48, num_attention_heads=40, num_key_value_heads=8, head_dim=128,
            max_position_embeddings=262144 if base else (10485760 if scout else 1048576),
            pad_token_id=200018, bos_token_id=200000, eos_token_id=[200001, 200007, 200008],
            attention_chunk_size=8192, use_qk_norm=scout, rope_scaling=scaling,
            num_local_experts=16 if scout else 128, interleave_moe_layer_step=1 if scout else 2,
        )
