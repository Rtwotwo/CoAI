"""Native configuration for CLIP, spatial video pooling and Vicuna.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/configuration_llava_next_video.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
"""

from dataclasses import dataclass, replace

from ..llava_next import LlavaNextConfig


@dataclass(frozen=True)
class LlavaNextVideoConfig(LlavaNextConfig):
    """Describe a tiny offline model or the published Vicuna 7B architecture.

    Images use the inherited AnyRes canvases. Each video frame has one square
    patch grid. Its pooled area determines the exact number of video markers.
    The upstream video_seq_length field is advisory and does not fix clip length.
    """

    model_type = "llava_next_video"
    video_token_index: int = 126
    spatial_pool_mode: str = "average"
    spatial_pool_stride: int = 2
    spatial_pool_out_channels: int | None = None
    video_seq_length: int = 288

    def __post_init__(self):
        """Check both marker namespaces and the pool-to-projector geometry."""
        super().__post_init__()
        text, vision = self.text_config, self.vision_config
        eos = text.eos_token_id if isinstance(text.eos_token_id, (list, tuple)) else [text.eos_token_id]
        reserved = (self.image_token_id, self.pad_token_id, text.pad_token_id, text.bos_token_id, *eos)
        marker = self.video_token_index
        if type(marker) is not int or not 0 <= marker < self.vocab_size or marker in reserved:
            raise ValueError("Video markers require a distinct in-vocabulary ID")
        if self.spatial_pool_mode not in ("average", "max", "conv"):
            raise ValueError("Choose average, max or conv spatial pooling")
        stride = self.spatial_pool_stride
        if type(stride) is not int or not 1 <= stride <= vision.image_size // vision.patch_size:
            raise ValueError("Spatial pool stride must fit the CLIP patch grid")
        width = self.spatial_pool_out_channels
        if width is None:
            width = vision.hidden_size
            object.__setattr__(self, "spatial_pool_out_channels", width)
        if type(width) is not int or width < 1:
            raise ValueError("Spatial pool output width must be a positive integer")
        if self.spatial_pool_mode == "conv" and (len(self.feature_indices) != 1 or width != vision.hidden_size):
            raise ValueError("Convolution requires one CLIP layer and the shared projector input width")
        if type(self.video_seq_length) is not int or self.video_seq_length < 1:
            raise ValueError("video_seq_length must be a positive integer")

    @property
    def video_token_id(self) -> int:
        """Return the vocabulary ID reserved for a single pooled video patch."""
        return self.video_token_index

    @property
    def media_ids(self) -> tuple[int, int]:
        """Return both reserved IDs for text-only sampling and branch validation."""
        return self.image_token_id, self.video_token_id

    @property
    def recipe_context_length(self) -> int:
        """Return the planning ceiling implied by the published linear RoPE factor.

        https://llava-vl.github.io/blog/2024-04-30-llava-next-video/
        The checkpoint keeps the original 4096 in its serialized Llama config.
        For linear scaling each physical step advances the phase by 1 / factor.
        This geometric limit says nothing about long-context accuracy.
        """
        base = self.text_config.max_position_embeddings
        scaling = self.text_config.rope_scaling or {}
        if scaling.get("rope_type", scaling.get("type")) == "linear":
            return int(base * scaling["factor"])
        return base

    @property
    def video_tokens_per_frame(self) -> int:
        """Count complete non-overlapping windows along both spatial axes."""
        vision = self.vision_config
        return (vision.image_size // vision.patch_size // self.spatial_pool_stride) ** 2

    @classmethod
    def released(cls, size: str = "7b"):
        """Build the published 7B metadata with linear RoPE and no weight allocation."""
        if size != "7b":
            raise ValueError("The supported LLaVA-NeXT-Video profile is 7b")
        base = LlavaNextConfig.released(size)
        return cls(
            vision_config=base.vision_config,
            text_config=replace(base.text_config, rope_scaling={"type": "linear", "factor": 2.5}),
            image_token_index=32001, video_token_index=32000, pad_token_id=0,
        )

    @classmethod
    def from_dict(cls, values):
        """Accept native and HF metadata, including sparse legacy Llama settings."""
        data = dict(values)
        if "video_token_id" in data:
            if data.setdefault("video_token_index", data["video_token_id"]) != data["video_token_id"]:
                raise ValueError("Conflicting video token IDs")
        if "architectures" in data or "transformers_version" in data:
            data.setdefault("image_token_index", data.get("image_token_id", 32001))
            data.setdefault("video_token_index", 32000)
        return super().from_dict(data)

    def to_transformers_dict(self):
        """Preserve the nested tower settings, spatial pool and both marker IDs."""
        return {
            **super().to_transformers_dict(),
            "architectures": ["LlavaNextVideoForConditionalGeneration"],
        }
