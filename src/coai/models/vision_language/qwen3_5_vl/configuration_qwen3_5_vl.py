"""Dense Qwen3.5 with a hybrid decoder and a single visual merger.

Reference configurations
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/configuration_qwen3_5.py
"""

from dataclasses import asdict, dataclass, field, fields, replace

from ....configuration_utils import PretrainedConfig
from ...language.qwen3_5 import Qwen3_5TextConfig
from ..qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig


@dataclass(frozen=True)
class Qwen3_5VisionConfig(Qwen3VLVisionConfig):
    """Qwen3.5 injects merged visual tokens once, before decoder layer zero."""

    depth: int = 2
    deepstack_visual_indexes: tuple[int, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if self.deepstack_visual_indexes:
            raise ValueError("Qwen3.5 requires a single visual merger without DeepStack")


def _tiny_text(text_class=Qwen3_5TextConfig, **options):
    return text_class(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        partial_rotary_factor=0.5, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=12, delta_chunk_size=16,
        attention_backend="sdpa", **options,
    )


def _vision(value, vision_class, model_type):
    if isinstance(value, Qwen3VLVisionConfig):
        return vision_class(**asdict(value))
    if not isinstance(value, dict):
        raise TypeError("Expected a vision configuration or its serialized fields")
    options = dict(value)
    if options.get("model_type", model_type) not in (model_type, f"{model_type}_vision"):
        raise ValueError("Expected a Qwen3.5 vision tower")
    if options.get("quantization_config") or options.get("auto_map"):
        raise ValueError("Expected an unquantized native vision configuration")
    keys = {item.name for item in fields(vision_class)}
    return vision_class(**{k: v for k, v in options.items() if k in keys})


@dataclass(frozen=True)
class Qwen3_5Config(PretrainedConfig):
    """Compose Qwen3.5 towers without changing standalone text checkpoints.

    Default dimensions are deliberately small. Use released() for the
    0.8B geometry, or from_pretrained() to read an offline configuration.
    The three section lengths count *rotated pairs*, not full head width.
    """

    model_type = "qwen3_5"
    text_config_class = Qwen3_5TextConfig
    vision_config_class = Qwen3_5VisionConfig
    architecture = "Qwen3_5ForConditionalGeneration"
    text_config: Qwen3_5TextConfig = field(default_factory=_tiny_text)
    vision_config: Qwen3_5VisionConfig = field(default_factory=Qwen3_5VisionConfig)
    image_token_id: int = 124
    video_token_id: int = 125
    vision_start_token_id: int = 126
    vision_end_token_id: int = 127
    mrope_section: tuple[int, int, int] | None = None
    mtp_num_hidden_layers: int | None = None
    tie_word_embeddings: bool | None = None
    attention_backend: str | None = None
    gradient_checkpointing: bool | None = None

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def media_ids(self):
        return self.image_token_id, self.video_token_id, self.vision_start_token_id, self.vision_end_token_id

    def __post_init__(self):
        text = self.text_config
        raw = text if isinstance(text, dict) else {}
        if isinstance(text, dict):
            container = {"text_config": raw}
            if self.tie_word_embeddings is not None:
                container["tie_word_embeddings"] = self.tie_word_embeddings
            text = self.text_config_class.from_text_config(container)
        if not isinstance(text, self.text_config_class) or text.model_type != self.text_config_class.model_type:
            raise TypeError(f"Expected a {self.text_config_class.model_type} tower")
        if raw.get("mtp_use_dedicated_embeddings", False):
            raise ValueError("Separate MTP token tables are unsupported")
        if raw.get("mamba_ssm_dtype", "float32") not in (None, "float32"):
            raise ValueError("Recurrent matrices use float32 accumulation")
        rope = raw.get("rope_parameters") or {}
        if rope.get("mrope_interleaved", True) is not True:
            raise ValueError("Qwen3.5 requires interleaved rotary sections")
        sections = self.mrope_section
        if sections is None:
            sections = rope.get("mrope_section")
        elif "mrope_section" in rope and tuple(sections) != tuple(rope["mrope_section"]):
            raise ValueError("Conflicting M-RoPE sections")
        pairs = text.rotary_width // 2
        if sections is None:
            sections = ((pairs + 2) // 3, (pairs + 1) // 3, pairs // 3)
        if (not isinstance(sections, (tuple, list)) or len(sections) != 3
                or any(type(n) is not int or n < 0 for n in sections) or sum(sections) != pairs
                or sections[1] > (pairs + 1) // 3 or sections[2] > pairs // 3):
            raise ValueError("Interleaved M-RoPE sections must fit the partial rotary prefix")
        depth = self.mtp_num_hidden_layers
        if depth is None:
            depth = raw.get("mtp_num_hidden_layers", 0)
        if type(depth) is not int or depth < 0 or depth != raw.get("mtp_num_hidden_layers", depth):
            raise ValueError("Expected a consistent nonnegative MTP depth")
        vision = _vision(self.vision_config, self.vision_config_class, self.model_type)
        if vision.out_hidden_size != text.dim:
            raise ValueError("Vision merger output must equal text width")
        if len(set(self.media_ids)) != 4 or any(
            type(token) is not int or not 0 <= token < text.vocab_size for token in self.media_ids
        ):
            raise ValueError("Expected four distinct, in-vocabulary media token IDs")
        controls = [text.pad_token_id, text.bos_token_id]
        controls.extend(text.eos_token_id if isinstance(text.eos_token_id, list) else [text.eos_token_id])
        if set(controls).intersection(self.media_ids):
            raise ValueError("Media IDs cannot overlap text controls")
        tied = text.tie_word_embeddings if self.tie_word_embeddings is None else self.tie_word_embeddings
        backend = text.attention_backend if self.attention_backend is None else self.attention_backend
        checkpointing = (text.gradient_checkpointing if self.gradient_checkpointing is None
                         else self.gradient_checkpointing)
        if type(tied) is not bool or type(checkpointing) is not bool:
            raise ValueError("Expected boolean tying and checkpointing settings")
        if backend not in ("sdpa", "eager"):
            raise ValueError("Choose sdpa or eager attention")
        text = replace(text, attention_backend=backend, gradient_checkpointing=checkpointing,
                       tie_word_embeddings=tied)
        for key, value in dict(text_config=text, vision_config=vision, mrope_section=tuple(sections),
                               tie_word_embeddings=tied, gradient_checkpointing=checkpointing,
                               attention_backend=backend, mtp_num_hidden_layers=depth).items():
            object.__setattr__(self, key, value)

    @classmethod
    def released(cls):
        """Match the Qwen3.5-0.8B base checkpoint, including its draft head."""
        vision = Qwen3_5VisionConfig(
            depth=12, hidden_size=768, num_heads=12, intermediate_size=3072,
            patch_size=16, num_position_embeddings=2304, out_hidden_size=1024,
        )
        return cls(text_config=Qwen3_5TextConfig(eos_token_id=248044), vision_config=vision,
                   image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
                   vision_end_token_id=248054, mrope_section=(11, 11, 10), mtp_num_hidden_layers=1)

    @classmethod
    def from_dict(cls, values):
        raw = dict(values)
        if raw.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a Qwen3.5 multimodal checkpoint")
        if raw.get("quantization_config") or raw.get("auto_map"):
            raise ValueError("Expected unquantized Qwen3.5 weights without custom code")
        if "architectures" in raw or "transformers_version" in raw:
            if not {"text_config", "vision_config"} <= raw.keys():
                raise ValueError("A published multimodal configuration must describe both towers")
            known = {entry.name for entry in fields(cls)}
            raw = {k: v for k, v in raw.items() if k in known}
        return cls(**raw)

    def to_dict(self):
        """Round-trip native execution settings alongside the public nested schema."""
        data = super().to_dict()
        text = data["text_config"] = self.text_config.to_dict()
        text["rope_parameters"].update(mrope_interleaved=True, mrope_section=list(data.pop("mrope_section")))
        text.update(mtp_num_hidden_layers=data.pop("mtp_num_hidden_layers"),
                    mtp_use_dedicated_embeddings=False, attn_output_gate=True, mamba_ssm_dtype="float32")
        data["vision_config"]["model_type"] = self.model_type
        return data

    def to_transformers_dict(self):
        """Drop CoAI execution settings when exporting SafeTensors."""
        data = self.to_dict()
        data["text_config"]["layer_types"] = list(data["text_config"]["layer_types"])
        data["vision_config"]["deepstack_visual_indexes"] = []
        data["architectures"] = [self.architecture]
        data.pop("attention_backend")
        data.pop("gradient_checkpointing")
        for key in ("delta_backend", "delta_chunk_size", "delta_chunks_per_batch",
                    "attention_backend", "gradient_checkpointing"):
            data["text_config"].pop(key, None)
        return data
