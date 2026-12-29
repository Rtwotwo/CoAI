"""PaliGemma and PaliGemma 2 geometry for SigLIP plus a Gemma PrefixLM.

References
https://arxiv.org/abs/2407.07726
https://arxiv.org/abs/2412.03555
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/paligemma
"""

from dataclasses import asdict, dataclass, field, fields
import math

from ....configuration_utils import PretrainedConfig


def _positive(**options):
    for name, value in options.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PaliGemmaVisionConfig:
    """Fixed-resolution SigLIP tower producing one feature per patch."""

    image_size: int = 16
    patch_size: int = 4
    num_channels: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    hidden_act: str = "gelu_pytorch_tanh"
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    vision_use_head: bool = False

    def __post_init__(self):
        _positive(image_size=self.image_size, patch_size=self.patch_size, channels=self.num_channels,
                  width=self.hidden_size, intermediate_size=self.intermediate_size,
                  layers=self.num_hidden_layers, heads=self.num_attention_heads)
        if self.image_size % self.patch_size or self.hidden_size % self.num_attention_heads:
            raise ValueError("Vision patch grid and heads must divide evenly")
        if not 0 <= self.attention_dropout < 1 or not 0 < self.layer_norm_eps < math.inf:
            raise ValueError("Invalid vision dropout or normalization epsilon")
        if self.hidden_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError("Expected a SigLIP GELU activation")

    @property
    def num_image_tokens(self):
        return (self.image_size // self.patch_size) ** 2


@dataclass(frozen=True)
class PaliGemmaTextConfig:
    """Text decoder coordinates. Gemma 2 uses a separate query scale and four norms."""

    model_type: str = "gemma"
    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.
    attention_bias: bool = False
    hidden_activation: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int | None = 1
    query_pre_attn_scalar: float | None = None
    attn_logit_softcapping: float | None = 50.
    final_logit_softcapping: float | None = 30.
    sliding_window: int = 4096

    def __post_init__(self):
        if self.model_type not in ("gemma", "gemma2"):
            raise ValueError("Expected a Gemma or Gemma 2 text stack")
        _positive(vocab_size=self.vocab_size, hidden_size=self.hidden_size,
                  intermediate_size=self.intermediate_size, num_hidden_layers=self.num_hidden_layers,
                  num_attention_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
                  head_dim=self.head_dim, max_position_embeddings=self.max_position_embeddings,
                  sliding_window=self.sliding_window)
        if self.head_dim % 2 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Gemma requires even head width and integral KV groups")
        if self.query_pre_attn_scalar is None:
            object.__setattr__(self, "query_pre_attn_scalar", float(self.head_dim))
        for x in (self.rope_theta, self.rms_norm_eps, self.initializer_range, self.query_pre_attn_scalar):
            if not 0 < x < math.inf:
                raise ValueError("Decoder scales must be positive and finite")
        for cap in (self.attn_logit_softcapping, self.final_logit_softcapping):
            if cap is not None and not 0 < cap < math.inf:
                raise ValueError("Soft caps must be positive finite values")
        if self.hidden_activation not in ("gelu_pytorch_tanh", "gelu") or not 0 <= self.attention_dropout < 1:
            raise ValueError("Invalid Gemma activation or dropout")
        for x in (self.bos_token_id, self.pad_token_id, self.eos_token_id):
            if x is not None and (type(x) is not int or not 0 <= x < self.vocab_size):
                raise ValueError("Text control tokens must be in the vocabulary")
        if self.pad_token_id is None or self.bos_token_id is None:
            raise ValueError("Specify pad and BOS IDs")

    @property
    def second_generation(self):
        return self.model_type == "gemma2"


def _section(cls, raw, external=False):
    if isinstance(raw, cls):
        return raw
    values = dict(raw)
    if external:
        if cls is PaliGemmaVisionConfig:
            if values.get("model_type", "siglip_vision_model") != "siglip_vision_model":
                raise ValueError("Unsupported vision tower")
            values.setdefault("vision_use_head", True)
        else:
            if values.get("rope_scaling"):
                raise ValueError("Only the standard PaliGemma RoPE layout is supported")
            if not values.get("hidden_activation"):
                values["hidden_activation"] = values.get("hidden_act", "gelu_pytorch_tanh")
            if values.get("model_type") == "gemma2":
                values.setdefault("query_pre_attn_scalar", 256)
        allowed = {f.name for f in fields(cls)}
        values = {k: v for k, v in values.items() if k in allowed}
    return cls(**values)


@dataclass(frozen=True)
class PaliGemmaConfig(PretrainedConfig):
    """One upstream family identifier with a nested Gemma generation selector.

    The default models are tiny. Inspect published layouts on a meta
    device before allocating their weights. The visual marker may lie immediately
    outside the LM vocabulary. It is replaced before the embedding lookup.
    """

    model_type = "paligemma"
    vision_config: PaliGemmaVisionConfig = field(default_factory=PaliGemmaVisionConfig)
    text_config: PaliGemmaTextConfig = field(default_factory=PaliGemmaTextConfig)
    image_token_index: int = 127
    tie_word_embeddings: bool = True
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False
    local_answer_window: bool = False
    attention_tile_size: int | None = None

    def __post_init__(self):
        text = _section(PaliGemmaTextConfig, self.text_config)
        vision = _section(PaliGemmaVisionConfig, self.vision_config)
        object.__setattr__(self, "text_config", text)
        object.__setattr__(self, "vision_config", vision)
        if type(self.image_token_index) is not int or self.image_token_index < 0:
            raise ValueError("Expected a nonnegative image token index")
        if self.image_token_index in (text.pad_token_id, text.bos_token_id, text.eos_token_id):
            raise ValueError("The image token cannot coincide with a text control token")
        if self.attention_backend not in ("sdpa", "eager"):
            raise ValueError("Choose eager or sdpa attention")
        if self.attention_tile_size is not None:
            _positive(attention_tile_size=self.attention_tile_size)
        if self.local_answer_window and not text.second_generation:
            raise ValueError("Only the Gemma 2 stack supports local answer attention")

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_index,)

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if options.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a PaliGemma checkpoint")
        if options.get("quantization_config"):
            raise ValueError("Convert quantized checkpoint tensors before import")
        if "architectures" in options or "transformers_version" in options:
            if not {"text_config", "vision_config"} <= options.keys():
                raise ValueError("External archives must describe both towers")
            text = _section(PaliGemmaTextConfig, options["text_config"], True)
            vision = _section(PaliGemmaVisionConfig, options["vision_config"], True)
            if options.get("projection_dim", text.hidden_size) != text.hidden_size:
                raise ValueError("Vision projection must match decoder width")
            return cls(
                vision_config=vision, text_config=text,
                image_token_index=options.get("image_token_index", options.get("image_token_id", 256000)),
                tie_word_embeddings=options.get("tie_word_embeddings", True),
            )
        return cls(**options)

    def to_transformers_dict(self):
        """Export an ordinary prefix LM with the upstream SigLIP and Gemma schema."""
        if self.local_answer_window:
            raise ValueError("Local answer windows are a native research option")
        text = asdict(self.text_config)
        if not self.text_config.second_generation:
            for key in ("query_pre_attn_scalar", "attn_logit_softcapping", "final_logit_softcapping", "sliding_window"):
                text.pop(key)
        text.update(tie_word_embeddings=self.tie_word_embeddings, hidden_act=text["hidden_activation"])
        vision = dict(asdict(self.vision_config), model_type="siglip_vision_model")
        return dict(
            architectures=["PaliGemmaForConditionalGeneration"], model_type=self.model_type,
            vision_config=vision, text_config=text, vocab_size=self.vocab_size,
            projection_dim=text["hidden_size"], hidden_size=text["hidden_size"],
            image_token_index=self.image_token_index, tie_word_embeddings=self.tie_word_embeddings,
            pad_token_id=text["pad_token_id"], bos_token_id=text["bos_token_id"], eos_token_id=text["eos_token_id"],
        )
