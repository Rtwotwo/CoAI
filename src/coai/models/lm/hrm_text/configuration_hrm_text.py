"""HRM-Text schedule and geometry for native CoAI and upstream snapshots.

https://huggingface.co/sapientinc/HRM-Text-1B/blob/main/config.json
https://github.com/huggingface/transformers/tree/v5.15.1/src/transformers/models/hrm_text
"""

import math
from dataclasses import dataclass, fields

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class HrmTextConfig(PretrainedConfig):
    """Describe physical layers independently from the recurrent unrolling.

    The public 1B configuration uses num_hidden_layers for the physical
    depth of each stack. Reserialized Transformers configs can instead
    include both effective depth and num_layers_per_stack.
    """

    model_type = "hrm_text"
    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_layers_per_stack: int = 2
    num_attention_heads: int = 4
    head_dim: int | None = None
    H_cycles: int = 2
    L_cycles: int = 3
    L_bp_cycles: tuple[int, ...] | None = None
    max_position_embeddings: int = 4096
    rope_theta: float = 10000.
    rope_parameters: dict | None = None
    embedding_scale: float | None = None
    initializer_range: float | None = None
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.
    prefix_lm: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int = 1
    eos_token_id: int | None = 2
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        """Validate schedule, rotary geometry and the selective backward policy."""
        positive = (self.vocab_size, self.hidden_size, self.intermediate_size, self.num_layers_per_stack,
                    self.num_attention_heads, self.H_cycles, self.L_cycles, self.max_position_embeddings)
        if any(type(n) is not int or n <= 0 for n in positive):
            raise ValueError("All dimensions and both cycle counts must be positive integers")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError("Provide head_dim when hidden width does not divide evenly")
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if type(self.head_dim) is not int or self.head_dim < 2 or self.head_dim % 2:
            raise ValueError("Rotary head width must be a positive even integer")
        if self.attention_backend not in ("sdpa", "eager") or not 0 <= self.attention_dropout < 1:
            raise ValueError("Expected SDPA or eager attention and dropout in [0, 1)")
        if type(self.prefix_lm) is not bool or type(self.gradient_checkpointing) is not bool:
            raise ValueError("Prefix and gradient checkpointing switches must be boolean")
        if self.embedding_scale is None:
            object.__setattr__(self, "embedding_scale", math.sqrt(self.hidden_size))
        if self.initializer_range is None:
            object.__setattr__(self, "initializer_range", self.hidden_size ** -0.5)
        if not all(0 < v < math.inf for v in (self.embedding_scale, self.initializer_range, self.rms_norm_eps)):
            raise ValueError("Expected positive finite initialization and normalization scales")
        for token in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
            if token is not None and (type(token) is not int or not 0 <= token < self.vocab_size):
                raise ValueError("Special token ID outside the vocabulary")
        bp = (self.L_cycles,) * self.H_cycles if self.L_bp_cycles is None else tuple(self.L_bp_cycles)
        if len(bp) > self.H_cycles or any(type(n) is not int or not 0 <= n <= self.L_cycles for n in bp):
            raise ValueError("Invalid number of differentiable L invocations per model loop")
        object.__setattr__(self, "L_bp_cycles", (1,) * (self.H_cycles - len(bp)) + bp)
        rope = dict(self.rope_parameters or {})
        kind = rope.get("rope_type", "default")
        if kind not in ("default", "yarn") or not 1 < rope.get("rope_theta", self.rope_theta) < math.inf:
            raise ValueError("Expected default or YaRN rotary frequencies")
        if kind == "yarn":
            if not (1 <= rope.get("factor", 0) < math.inf and
                    0 < rope.get("beta_slow", 1) <= rope.get("beta_fast", 32) < math.inf and
                    0 < rope.get("original_max_position_embeddings", 0) < math.inf):
                raise ValueError("Invalid YaRN scaling, context or rotation bounds")

    @property
    def num_hidden_layers(self):
        """Count logical cache slots, including every visit to a shared stack."""
        return self.num_layers_per_stack * self.H_cycles * (self.L_cycles + 1)

    @property
    def schedule(self):
        return (("L",) * self.L_cycles + ("H",)) * self.H_cycles

    @classmethod
    def released(cls):
        """Return the Sapient HRM-Text-1B architecture without allocating tensors."""
        return cls(vocab_size=65536, hidden_size=1536, intermediate_size=4096,
                   num_layers_per_stack=16, num_attention_heads=12, head_dim=128,
                   initializer_range=0.025515518153991442, L_bp_cycles=(0, 3),
                   pad_token_id=5, bos_token_id=6, eos_token_id=11)

    @classmethod
    def from_dict(cls, values):
        data = dict(values)
        if data.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected HRM-Text config")
        if any(data.pop(k, False) for k in ("attention_bias", "mlp_bias", "tie_word_embeddings",
                                          "quantization_config")) or data.pop("hidden_act", "silu") != "silu":
            raise ValueError("Expected floating, untied, bias-free SwiGLU weights")
        if data.pop("num_key_value_heads", None) not in (None, data.get("num_attention_heads", cls.num_attention_heads)):
            raise ValueError("HRM-Text requires one KV head per query head")
        layers = data.pop("num_hidden_layers", None)
        if layers is not None:
            data.setdefault("num_layers_per_stack", layers)
        if "architectures" in data or "transformers_version" in data:
            allowed = {f.name for f in fields(cls)}
            data = {k: v for k, v in data.items() if k in allowed}
        config = cls(**data)
        if layers not in (None, config.num_layers_per_stack, config.num_hidden_layers):
            raise ValueError("Physical depth disagrees with cycle schedule")
        return config
