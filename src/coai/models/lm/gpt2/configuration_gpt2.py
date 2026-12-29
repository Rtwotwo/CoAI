"""Configuration and on-disk schema translation for GPT-2."""
# GPT-2 reference: https://github.com/openai/gpt-2

from dataclasses import dataclass, fields
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class GPT2Config(PretrainedConfig):
    """Configure a decoder with learned absolute positions.

    The first nine fields retain the positional constructor of CoAI 0.8.
    Use from_dict for Transformers names such as n_embd or n_layer.
    The three dropout rates have distinct sites in the computation graph.
    New configurations retain the original CoAI dropout defaults.
    """

    model_type = "coai_gpt2"

    vocab_size: int
    dim: int = 256
    layers: int = 4
    heads: int = 8
    hidden_dim: int = 1024
    max_positions: int = 1024
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    embedding_dropout: float | None = None
    attention_dropout: float = 0.0
    activation_function: str = "gelu_new"
    initializer_range: float = 0.02
    scale_attn_weights: bool = True
    scale_attn_by_inverse_layer_idx: bool = False
    reorder_and_upcast_attn: bool = False
    add_cross_attention: bool = False
    attention_backend: str = "eager"
    gradient_checkpointing: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    num_labels: int = 2
    classifier_dropout: float = 0.1
    problem_type: str | None = None
    summary_type: str = "cls_index"
    summary_first_dropout: float = 0.1
    summary_last_dropout: float = 0.
    summary_activation: str | None = None

    def __post_init__(self):
        sizes = (self.vocab_size, self.dim, self.heads, self.layers, self.hidden_dim,
                 self.max_positions, self.num_labels)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("GPT dimensions must be positive integers")
        if self.dim % self.heads:
            raise ValueError("The number of heads must divide the embedding width")
        if self.embedding_dropout is None:
            object.__setattr__(self, "embedding_dropout", self.dropout)
        rates = (self.dropout, self.embedding_dropout, self.attention_dropout,
                 self.classifier_dropout, self.summary_first_dropout, self.summary_last_dropout)
        if any(not 0 <= value < 1 for value in rates):
            raise ValueError("Dropout rates must lie in [0, 1)")
        if not 0 < self.norm_eps < math.inf or not 0 < self.initializer_range < math.inf:
            raise ValueError("Invalid normalization epsilon or initialization scale")
        if self.activation_function not in ("gelu_new", "gelu", "gelu_pytorch_tanh", "relu", "silu"):
            raise ValueError("Unknown GPT-2 feed-forward activation")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Use the eager or sdpa attention backend")
        if self.pad_token_id is not None and not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("Padding token lies outside the vocabulary")
        if self.problem_type not in (None, "regression", "single_label_classification", "multi_label_classification"):
            raise ValueError("Unknown sequence classification objective")
        if self.summary_type not in ("last", "first", "cls_index", "mean"):
            raise ValueError("Unsupported multiple-choice summary")
        if self.summary_activation not in (None, "tanh"):
            raise ValueError("Unsupported multiple-choice activation")

    @property
    def head_dim(self) -> int:
        """Return the width of a projected attention head."""
        return self.dim // self.heads

    @property
    def tie_word_embeddings(self) -> bool:
        """Expose the tied-weight contract used by checkpoint inspection."""
        return self.tie_embeddings

    @classmethod
    def from_dict(cls, values: dict):
        """Accept local metadata and the standard Transformers GPT-2 schema.

        Native config errors propagate rather than silently enabling full
        upstream dimensions. Upstream files may include unrelated tokenizer
        and generation metadata that the model does not consume.
        """
        options = dict(values)
        source = options.pop("model_type", None)
        if source not in (None, cls.model_type, "gpt2"):
            raise ValueError("Expected a GPT-2 configuration")
        if options.get("auto_map") or options.get("quantization_config") or options.get("pruned_heads"):
            raise ValueError("Only standard unpruned floating-point GPT-2 is supported")
        if source != "gpt2" and "n_embd" not in options:
            return cls(**options)
        if not options.get("summary_use_proj", True) or not options.get("summary_proj_to_labels", True):
            raise ValueError("Only projected GPT-2 summaries are supported")
        if options.get("summary_activation") == "":
            options["summary_activation"] = None
        aliases = {
            "n_embd": "dim", "n_head": "heads", "n_layer": "layers",
            "n_inner": "hidden_dim", "n_positions": "max_positions",
            "resid_pdrop": "dropout", "embd_pdrop": "embedding_dropout",
            "attn_pdrop": "attention_dropout", "layer_norm_epsilon": "norm_eps",
            "tie_word_embeddings": "tie_embeddings",
        }
        for external, local in aliases.items():
            if external in options:
                if local in options and options[local] != options[external]:
                    raise ValueError(f"Conflicting GPT-2 settings for {local}")
                options[local] = options.pop(external)
        options.setdefault("dim", 768)
        options.setdefault("heads", 12)
        options.setdefault("layers", 12)
        options.setdefault("vocab_size", 50257)
        if options.get("hidden_dim") is None:
            options["hidden_dim"] = 4 * options["dim"]
        for key in ("dropout", "attention_dropout", "embedding_dropout"):
            options.setdefault(key, 0.1)
        if options.get("classifier_dropout") is None:
            options["classifier_dropout"] = options.get("hidden_dropout") or 0.1
        if "id2label" in options:
            options.setdefault("num_labels", len(options["id2label"]))
        names = {field.name for field in fields(cls)}
        return cls(**{name: value for name, value in options.items() if name in names})

    def upstream_dict(self) -> dict:
        """Serialize the layout needed to reconstruct the original tensor names."""
        return dict(
            model_type="gpt2",
            vocab_size=self.vocab_size,
            n_positions=self.max_positions,
            n_embd=self.dim,
            n_head=self.heads,
            n_layer=self.layers,
            n_inner=self.hidden_dim,
            activation_function=self.activation_function,
            resid_pdrop=self.dropout,
            embd_pdrop=self.embedding_dropout,
            attn_pdrop=self.attention_dropout,
            layer_norm_epsilon=self.norm_eps,
            initializer_range=self.initializer_range,
            tie_word_embeddings=self.tie_embeddings,
            scale_attn_weights=self.scale_attn_weights,
            scale_attn_by_inverse_layer_idx=self.scale_attn_by_inverse_layer_idx,
            reorder_and_upcast_attn=self.reorder_and_upcast_attn,
            add_cross_attention=self.add_cross_attention,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            num_labels=self.num_labels,
            classifier_dropout=self.classifier_dropout,
            problem_type=self.problem_type,
            summary_type=self.summary_type,
            summary_activation=self.summary_activation,
            summary_first_dropout=self.summary_first_dropout,
            summary_last_dropout=self.summary_last_dropout,
        )
