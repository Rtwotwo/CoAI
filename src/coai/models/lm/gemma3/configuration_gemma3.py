"""Google Gemma 3 text checkpoint geometry and attention schedule.

https://arxiv.org/abs/2503.19786
https://github.com/google/gemma_pytorch/blob/main/gemma/config.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/configuration_gemma3.py
"""

from dataclasses import dataclass, fields
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class Gemma3TextConfig(PretrainedConfig):
    """Text tower with separate rotary bases for local and global layers.

    The defaults follow Transformers 4.57.3. An explicit layer list takes
    precedence over the older periodic schedule used in Google checkpoints.
    """

    model_type = "gemma3_text"
    per_layer_window = True
    mlp_bias = False

    vocab_size: int = 262208
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_activation: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 131072
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 1
    tie_word_embeddings: bool = True
    rope_theta: float = 1000000.
    rope_local_base_freq: float = 10000.
    rope_scaling: dict | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.
    query_pre_attn_scalar: float = 256.
    sliding_window: int = 4096
    sliding_window_pattern: int = 6
    layer_types: tuple[str, ...] | None = None
    final_logit_softcapping: float | None = None
    attn_logit_softcapping: float | None = None
    use_bidirectional_attention: bool = False
    attention_backend: str = "eager"
    gradient_checkpointing: bool = False
    compact_cache: bool = False

    @property
    def dim(self) -> int:
        return self.hidden_size

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    @property
    def hidden_act(self) -> str:
        return self.hidden_activation

    def __post_init__(self):
        sizes = (
            self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers,
            self.num_attention_heads, self.num_key_value_heads, self.head_dim,
            self.max_position_embeddings, self.sliding_window, self.sliding_window_pattern,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Decoder dimensions and window sizes must be positive integers")
        if self.head_dim % 2 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Gemma 3 requires even head width and integral KV groups")
        scales = (self.rope_theta, self.rope_local_base_freq, self.rms_norm_eps,
                  self.query_pre_attn_scalar, self.initializer_range)
        if any(not 0 < value < math.inf for value in scales):
            raise ValueError("Decoder scales must be finite and positive")
        for cap in (self.final_logit_softcapping, self.attn_logit_softcapping):
            if cap is not None and not 0 < cap < math.inf:
                raise ValueError("Soft caps must be finite and positive")
        if self.pad_token_id is not None and not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("Padding token outside the vocabulary")
        if type(self.compact_cache) is not bool:
            raise ValueError("compact_cache must be a boolean")
        if self.attention_backend not in ("sdpa", "eager") or not 0 <= self.attention_dropout < 1:
            raise ValueError("Expected eager or sdpa attention and a dropout probability in [0, 1)")
        if self.hidden_activation not in ("gelu_pytorch_tanh", "gelu", "gelu_new", "silu", "relu"):
            raise ValueError("Unsupported gated MLP activation")
        types = self.layer_types
        if types is None:
            types = tuple(
                "sliding_attention" if i % self.sliding_window_pattern else "full_attention"
                for i in range(1, self.num_hidden_layers + 1)
            )
        if len(types) != self.num_hidden_layers or set(types) - {"sliding_attention", "full_attention"}:
            raise ValueError("Expected one local or global attention type per layer")
        object.__setattr__(self, "layer_types", tuple(types))
        if self.rope_scaling is not None:
            if not isinstance(self.rope_scaling, dict):
                raise ValueError("Expected a dictionary of global RoPE settings")
            scaling = dict(self.rope_scaling)
            kind = scaling.get("rope_type", scaling.get("type", "default"))
            if kind not in ("default", "linear"):
                raise ValueError("Gemma 3 supports default or linear global RoPE")
            if kind == "linear" and not 1 <= scaling.get("factor", 0) < math.inf:
                raise ValueError("Invalid global RoPE scaling factor")
            object.__setattr__(self, "rope_scaling", scaling)

    @classmethod
    def from_dict(cls, values: dict):
        """Accept local text metadata and the nested HF text_config section."""
        data = dict(values)
        if data.get("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a gemma3_text checkpoint")
        if data.get("quantization_config") or data.get("auto_map"):
            raise ValueError("Expected unquantized weights without custom modeling code")
        if data.get("rope_parameters") or data.get("partial_rotary_factor", 1.) != 1.:
            raise ValueError("Expected the Transformers 4.57.3 Gemma 3 rotary layout")
        if {"dim", "hidden_dim", "layers", "heads", "kv_heads", "patterns"} & data.keys():
            raise ValueError("Use the upstream Gemma 3 dimension names")
        if "_sliding_window_pattern" in data:
            data.setdefault("sliding_window_pattern", data["_sliding_window_pattern"])
            # HF 4.57.3 serializes the exclusive bidirectional radius after
            # converting the constructor's total width. Recover an equivalent
            # width so the local mask applies that conversion exactly once.
            if data.get("use_bidirectional_attention") and "sliding_window" in data:
                data["sliding_window"] = max(1, 2 * (data["sliding_window"] - 1))
        if "hidden_act" in data and data["hidden_act"]:
            data.setdefault("hidden_activation", data["hidden_act"])
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def to_transformers_dict(self) -> dict:
        """Return text metadata suitable for a Gemma 3 multimodal container."""
        data = self.to_dict()
        data.pop("attention_backend")
        data.pop("gradient_checkpointing")
        data.pop("compact_cache")
        return data
