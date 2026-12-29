"""Configuration for Huginn's prelude, recurrent stack and coda.

The released configuration and class use the identifier "huginn_raven".
https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/config.json
https://arxiv.org/abs/2502.05171
"""

import math
from dataclasses import dataclass, fields

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class HuginnConfig(PretrainedConfig):
    """Small defaults for local experiments with the Huginn-0125 layout.

    The three layer counts describe independent weights. Only the middle
    stack is unrolled. The expected depth is used for initialization, not
    as a limit on the number of steps at inference time.
    """

    model_type = "huginn_raven"
    vocab_size: int = 256
    n_embd: int = 128
    n_heads: int = 4
    intermediate_size: int = 352
    block_size: int = 1024
    n_layers_in_prelude: int = 1
    n_layers_in_recurrent_block: int = 2
    n_layers_in_coda: int = 1
    mean_recurrence: int = 4
    mean_backprop_depth: int = 2
    norm_eps: float = 1e-6
    rope_base: float = 50_000.
    qk_bias: bool = True
    tie_embeddings: bool = True
    state_init: str = "like-init"
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None

    def __post_init__(self):
        for name in ("vocab_size", "n_embd", "n_heads", "intermediate_size", "block_size",
                     "n_layers_in_prelude", "n_layers_in_recurrent_block", "n_layers_in_coda",
                     "mean_recurrence", "mean_backprop_depth"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_embd % (2 * self.n_heads):
            raise ValueError("Each head needs an even number of rotary coordinates")
        for name in ("norm_eps", "rope_base"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for flag in (self.qk_bias, self.tie_embeddings, self.gradient_checkpointing):
            if type(flag) is not bool:
                raise ValueError("Expected boolean flags")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Expected eager or sdpa")
        if self.state_init not in ("like-init", "zero"):
            raise ValueError("Expected like-init or zero")
        for token in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
            if token is not None and (type(token) is not int or not 0 <= token < self.vocab_size):
                raise ValueError("Special token outside the vocabulary")

    @property
    def head_dim(self):
        return self.n_embd // self.n_heads

    @property
    def dim(self):
        """Feature width used by CoAI's scalar value head."""
        return self.n_embd

    @property
    def hidden_size(self):
        return self.n_embd

    @property
    def tie_word_embeddings(self):
        return self.tie_embeddings

    @property
    def initializer_range(self):
        return math.sqrt(2 / (5 * self.n_embd))

    def visits(self, num_steps: int) -> int:
        """Return the number of logical KV slots for a fixed-depth run."""
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        return self.n_layers_in_prelude + self.n_layers_in_recurrent_block * num_steps + self.n_layers_in_coda

    @classmethod
    def huginn_0125(cls):
        """The published 3.5B model. Use the meta device for inspection."""
        return cls(vocab_size=65536, n_embd=5280, n_heads=55, intermediate_size=17920,
                   block_size=4096, n_layers_in_prelude=2, n_layers_in_recurrent_block=4,
                   n_layers_in_coda=2, mean_recurrence=32, mean_backprop_depth=8,
                   bos_token_id=65504, eos_token_id=65505, pad_token_id=65509)

    @classmethod
    def from_dict(cls, values):
        """Read the public Raven metadata without resolving its auto_map."""
        data = dict(values)
        if data.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a Huginn configuration")
        options = {field.name: data.pop(field.name) for field in fields(cls) if field.name in data}
        cfg = cls(**options)
        constraints = {
            "architecture_class_name": "RecurrentGPT", "block_class_name": "SandwichBlock",
            "injection_type": "linear", "norm_class_name": "RMSNorm_llama",
            "mlp_class_name": "GatedMLP", "nonlin_name": "SiLU", "bias": False,
            "sampling_scheme": "poisson-lognormal-filling", "init_strategy": "takase",
            "n_layers": cfg.visits(1), "head_dim": cfg.head_dim, "num_key_value_heads": cfg.n_heads,
            "padded_vocab_size": cfg.vocab_size, "tie_word_embeddings": cfg.tie_embeddings,
            "effective_expected_depth": cfg.visits(cfg.mean_recurrence),
        }
        for name, expected in constraints.items():
            if data.pop(name, expected) != expected:
                raise ValueError(f"Unsupported Huginn setting for {name}")
        metadata = {"architectures", "auto_map", "transformers_version", "torch_dtype", "dtype",
                    "activation_checkpoint_impl", "init_orthogonal", "padding_multiple", "init_values"}
        if data.keys() - metadata:
            raise ValueError(f"Unknown Huginn settings: {sorted(data.keys() - metadata)}")
        return cfg
