"""Configuration for the alternating-window Cohere2 decoder.

Reference: https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere2/configuration_cohere2.py
"""

from dataclasses import asdict, dataclass, fields
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class Cohere2Config(PretrainedConfig):
    """Define a causal decoder with local rotary and global NoPE layers.

    The small defaults exercise a complete four-layer cycle. Explicit
    layer_types take precedence over sliding_window_pattern. A local
    window of W includes the query itself, so decoding retains W-1
    historical keys. query_chunk_size bounds the explicit score mask.
    """

    model_type = "cohere2"
    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int | None = 2
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    logit_scale: float = 0.0625
    rope_theta: float = 10000.0
    sliding_window: int = 16
    sliding_window_pattern: int = 4
    layer_types: tuple[str, ...] | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    eos_token_id: int | None = 2
    attention_backend: str = "sdpa"
    query_chunk_size: int = 256
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.num_key_value_heads is None:
            object.__setattr__(self, "num_key_value_heads", self.num_attention_heads)
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "sliding_window",
                     "sliding_window_pattern", "max_position_embeddings", "query_chunk_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Expected a positive integer for {name}")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError("Set head_dim explicitly for a non-divisible hidden size")
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if (type(self.head_dim) is not int or self.head_dim < 2 or self.head_dim % 2
                or self.num_attention_heads % self.num_key_value_heads):
            raise ValueError("Use even head dimensions and integral query groups")
        for value in (self.layer_norm_eps, self.initializer_range, self.logit_scale, self.rope_theta):
            if type(value) not in (int, float) or not 0 < value < math.inf:
                raise ValueError("Expected positive finite normalization, initialization and scaling values")
        if not 0 <= self.attention_dropout < 1 or self.attention_backend not in ("sdpa", "eager"):
            raise ValueError("Invalid dropout or attention backend")
        if self.hidden_act not in ("silu", "gelu", "gelu_pytorch_tanh"):
            raise ValueError("Unsupported gated MLP activation")
        for flag in (self.gradient_checkpointing, self.attention_bias, self.tie_word_embeddings):
            if type(flag) is not bool:
                raise ValueError("Boolean flags must be true or false")
        for token in (self.bos_token_id, self.pad_token_id, self.eos_token_id):
            if token is not None and (type(token) is not int or not 0 <= token < self.vocab_size):
                raise ValueError("Special token IDs must be in the vocabulary")
        schedule = self.layer_types
        if schedule is None:
            schedule = tuple(
                "full_attention" if (i + 1) % self.sliding_window_pattern == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            )
        if (not isinstance(schedule, (tuple, list)) or len(schedule) != self.num_hidden_layers
                or any(t not in ("full_attention", "sliding_attention") for t in schedule)):
            raise ValueError("Expected one sliding_attention or full_attention entry per layer")
        object.__setattr__(self, "layer_types", tuple(schedule))

    def window(self, layer: int) -> int | None:
        """Return a local window or None for global attention."""
        return self.sliding_window if self.layer_types[layer] == "sliding_attention" else None

    def retained_tokens(self, length: int) -> tuple[int, ...]:
        """Predict stored KV columns at a physical sequence boundary."""
        if type(length) is not int or not 0 <= length <= self.max_position_embeddings:
            raise ValueError("Invalid physical context length")
        return tuple(length if self.window(i) is None else min(length, self.sliding_window - 1)
                     for i in range(self.num_hidden_layers))

    @classmethod
    def from_dict(cls, values):
        raw = dict(values)
        if raw.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a cohere2 configuration")
        if raw.get("rope_scaling") is not None or (cls.model_type == "cohere2" and raw.get("use_qk_norm", False)):
            raise ValueError("Cohere2 supports unscaled rotary frequencies without QK normalization")
        raw.pop("rope_scaling", None)
        if cls.model_type == "cohere2":
            raw.pop("use_qk_norm", None)
        if "_sliding_window_pattern" in raw:
            raw.setdefault("sliding_window_pattern", raw.pop("_sliding_window_pattern"))
        if "architectures" in raw or "transformers_version" in raw:
            # Upstream uses MHA when num_key_value_heads is omitted.
            raw.setdefault("num_key_value_heads", None)
            raw = {field.name: raw[field.name] for field in fields(cls) if field.name in raw}
        return cls(**raw)

    def to_transformers_dict(self):
        values = asdict(self)
        values.update(model_type=self.model_type, layer_types=list(self.layer_types))
        return values
