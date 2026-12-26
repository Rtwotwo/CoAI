"""Vicuna LLaVA-NeXT geometry and local checkpoint metadata.

https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/config.json
https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf/blob/745cfbdb14dfeff9bcc6eb731937102e88ea3024/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/configuration_llava_next.py
"""

from dataclasses import dataclass, fields, replace

from ..llava import LlavaConfig


@dataclass(frozen=True)
class LlavaNextConfig(LlavaConfig):
    """CLIP and Llama settings with ordered AnyRes canvases in (height, width) pixels."""

    model_type = "llava_next"
    image_grid_pinpoints: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.vision_feature_select_strategy != "default":
            raise ValueError("Spatial CLIP merging requires dropping the class token")
        side = self.vision_config.image_size
        grid = self.image_grid_pinpoints
        if grid is None:
            grid = [(side * h, side * w) for h, w in ((1, 2), (2, 1), (2, 2), (3, 1), (1, 3))]
        if not isinstance(grid, (tuple, list)) or not grid or any(
            not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(type(v) is not int or v < side or v % side for v in pair) for pair in grid
        ):
            raise ValueError("Each AnyRes canvas must contain a positive whole grid of CLIP tiles")
        object.__setattr__(self, "image_grid_pinpoints", tuple(tuple(pair) for pair in grid))

    @classmethod
    def released(cls, size: str = "7b"):
        """Return the Vicuna v1.5 decoder and CLIP-L/14-336 used for LLaVA v1.6."""
        base = LlavaConfig.released(size)
        return cls(
            vision_config=base.vision_config, text_config=replace(base.text_config, pad_token_id=0),
            image_token_index=32000, pad_token_id=0,
        )

    @classmethod
    def from_dict(cls, values):
        if (values.get("model_type", cls.model_type) != cls.model_type or values.get("auto_map")
                or values.get("quantization_config") or not values.get("use_image_newline_parameter", True)):
            raise ValueError("Expected a dense LLaVA-NeXT checkpoint with a learned image newline")
        data = {f.name: values[f.name] for f in fields(cls) if f.name in values}
        if "image_token_id" in values:
            if data.setdefault("image_token_index", values["image_token_id"]) != values["image_token_id"]:
                raise ValueError("Conflicting image token IDs")
        if "architectures" in values or "transformers_version" in values:
            if not all(isinstance(data.get(k), dict) for k in ("text_config", "vision_config")):
                raise ValueError("Both CLIP and Llama configurations are required")
            text = data["text_config"]
            data.setdefault("image_token_index", 32000)
            data["tie_word_embeddings"] = text.get("tie_word_embeddings", False)
            if data.get("pad_token_id") is None:
                data["pad_token_id"] = text.get("pad_token_id")
        return cls(**data)

    def to_transformers_dict(self):
        return {
            **super().to_transformers_dict(), "architectures": ["LlavaNextForConditionalGeneration"],
            "image_grid_pinpoints": [list(pair) for pair in self.image_grid_pinpoints],
            "use_image_newline_parameter": True,
        }
