"""SmolVLM configurations for native and Transformers checkpoints.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/configuration_smolvlm.py
"""

from dataclasses import dataclass, field, fields

from ..idefics3.configuration_idefics3 import Idefics3Config, Idefics3TextConfig, Idefics3VisionConfig


@dataclass(frozen=True)
class SmolVLMVisionConfig(Idefics3VisionConfig):
    """SigLIP patch encoder with the SmolVLM vision serialization tag."""

    model_type = "smolvlm_vision"


@dataclass(frozen=True)
class SmolVLMTextConfig(Idefics3TextConfig):
    """Small Llama decoder with grouped queries and the 256M rotary base."""

    num_key_value_heads: int | None = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.


@dataclass(frozen=True)
class SmolVLMConfig(Idefics3Config):
    """A tiny two-tower model by default. Use released() for the 256M dimensions."""

    model_type: str = "smolvlm"
    vision_config: SmolVLMVisionConfig = field(default_factory=SmolVLMVisionConfig)
    text_config: SmolVLMTextConfig = field(default_factory=SmolVLMTextConfig)

    def __post_init__(self):
        if self.model_type != "smolvlm":
            raise ValueError("Expected a SmolVLM configuration")
        vision, text = self.vision_config, self.text_config
        if isinstance(vision, dict):
            vision = SmolVLMVisionConfig.from_dict(vision)
        if not isinstance(vision, SmolVLMVisionConfig):
            raise TypeError("Expected a SmolVLM vision configuration")
        if isinstance(text, dict):
            if text.get("qk_layer_norms") or text.get("rope_interleaved") or text.get("use_resampler"):
                raise ValueError("Unsupported SmolVLM text configuration")
            text = SmolVLMTextConfig.from_dict(text)
        # Keep token, grid and decoder validation identical across both families.
        checked = Idefics3Config(
            vision_config=vision, text_config=text, scale_factor=self.scale_factor,
            image_token_id=self.image_token_id, pad_token_id=self.pad_token_id,
            tie_word_embeddings=self.tie_word_embeddings, attention_backend=self.attention_backend,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        object.__setattr__(self, "vision_config", checked.vision_config)
        object.__setattr__(self, "text_config", checked.text_config)

    @classmethod
    def released(cls, size: str = "256m"):
        """Build either public small SigLIP tower with its matching text decoder."""
        if size not in ("256m", "500m"):
            raise ValueError("Choose 256m or 500m")
        small = size == "256m"
        return cls(
            vision_config=SmolVLMVisionConfig(
                image_size=512, patch_size=16, hidden_size=768, intermediate_size=3072,
                num_attention_heads=12, num_hidden_layers=12,
            ),
            text_config=SmolVLMTextConfig(
                vocab_size=49280, hidden_size=576 if small else 960, intermediate_size=1536 if small else 2560,
                num_hidden_layers=30 if small else 32, num_attention_heads=9 if small else 15,
                num_key_value_heads=3 if small else 5, max_position_embeddings=8192,
                initializer_range=1 / 24 if small else 0.02, pad_token_id=2,
            ),
            scale_factor=4, image_token_id=49190, pad_token_id=2,
        )

    @classmethod
    def from_dict(cls, values):
        """Accept the original Idefics3 tag only for the two verified geometries."""
        options = dict(values)
        if options.get("quantization_config") or options.get("auto_map"):
            raise ValueError("Expected dense SmolVLM weights without custom modeling code")
        if "transformers_version" not in options and "architectures" not in options:
            return cls(**options)

        vision, text = options.get("vision_config"), options.get("text_config")
        if not isinstance(vision, dict) or not isinstance(text, dict):
            raise ValueError("A Transformers checkpoint must describe both towers")
        if vision.get("auto_map") or vision.get("quantization_config"):
            raise ValueError("Unsupported SmolVLM vision configuration")
        legacy = options.get("model_type") == "idefics3"
        if legacy:
            options["model_type"] = cls.model_type
        if vision.get("model_type", "smolvlm_vision") not in ("smolvlm_vision", "smolvlm", "idefics3"):
            raise ValueError("Expected a SmolVLM vision tower")
        # The three video releases serialize only differences from the HF
        # tower defaults, plus a wrapper pad ID outside the text vocabulary.
        # Recover omitted fields without replacing explicit checkpoint values.
        if (not legacy and options.get("pad_token_id") == 128002 and text.get("pad_token_id") == 2
                and text.get("vocab_size") == 49280 and options.get("image_token_id") == 49190):
            from .configuration_smolvlm2 import smolvlm2_config

            sizes = {(576, 512, 16): "256m", (960, 512, 16): "500m", (2048, 384, 14): "2.2b"}
            size = sizes.get((text.get("hidden_size"), vision.get("image_size"), vision.get("patch_size")))
            if size is not None:
                base = smolvlm2_config(size)
                options["pad_token_id"] = base.pad_token_id
                options.setdefault("scale_factor", base.scale_factor)
                vision = {**base.vision_config.to_dict(), **vision}
                text = {**base.text_config.to_dict(), **text}
        options["vision_config"] = {
            f.name: vision[f.name] for f in fields(SmolVLMVisionConfig) if f.name in vision
        }
        options["text_config"] = {"pad_token_id": None, **text}
        options.setdefault("pad_token_id", text.get("pad_token_id"))
        config = cls(**{f.name: options[f.name] for f in fields(cls) if f.name in options})
        if legacy and config not in (cls.released("256m"), cls.released("500m")):
            raise ValueError("Only the original SmolVLM-256M-Instruct and 500M releases use the legacy tag here")
        return config

    def to_transformers_dict(self):
        options = super().to_transformers_dict()
        options["architectures"] = ["SmolVLMForConditionalGeneration"]
        return options
