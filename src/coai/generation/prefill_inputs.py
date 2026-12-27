"""Encode image/text requests once and right-pad selected rows for prefill.

The layout contracts come from CoAI's native processing modules under
src/coai/models/vision_language. In particular, processing_qwen3_vl.py
packs patches, processing_idefics3.py retains a batch axis, and the Pixtral
and AnyRes processors pad different axes of the image tensor.

Sources
-------
https://github.com/Rtwotwo/CoAI/tree/main/src/coai/models/vision_language
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/image_processing_pixtral.py
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next
"""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .prefix.batch import DENSE_FAMILIES
from ..models import (
    Idefics3Processor, InternVLProcessor, Llama4Processor, LlavaNextProcessor, LlavaProcessor,
    Ministral3Processor, Mistral3Processor, Qwen2_5_VLProcessor, Qwen3VLProcessor, SmolVLMProcessor,
)
from ..models.vision_language.llava_next.anyres import batch_layouts
from ..models.vision_language.mistral3.processing_mistral3 import image_sizes_for


_PROCESSORS = {
    "llama4": Llama4Processor,
    "llava": LlavaProcessor,
    "internvl": InternVLProcessor,
    "qwen3_vl": Qwen3VLProcessor,
    "qwen2_5_vl": Qwen2_5_VLProcessor,
    "smolvlm": SmolVLMProcessor,
    "idefics3": Idefics3Processor,
    "mistral3": Mistral3Processor,
    "ministral3_vl": Ministral3Processor,
    "llava_next": LlavaNextProcessor,
}
PREFILL_FAMILIES = tuple(_PROCESSORS)
_QWEN = ("qwen3_vl", "qwen2_5_vl")
_MASKED = ("smolvlm", "idefics3")
_PIXTRAL = ("mistral3", "ministral3_vl")


def _family(config):
    family = getattr(config, "model_type", None)
    if family not in PREFILL_FAMILIES:
        raise ValueError(f"Unsupported prefill model_type {family!r}")
    return family


@torch.no_grad()
def encode_prompts(config, rows: Sequence) -> tuple[dict[str, Tensor], ...]:
    """Process each row of token lists and CPU CHW images as a singleton.

    Keep native [1, length] IDs and masks, including any visible pad IDs.
    The processor validates vocabulary, reserved IDs and image geometry.
    SmolVLM and Idefics3 require normalized inputs here because tiled RGB
    expansion needs a tokenizer to render the image tags.
    """
    family = _family(config)
    processor = _PROCESSORS[family](config)
    if not isinstance(rows, Sequence) or not rows:
        raise ValueError("Expected a nonempty sequence of prompt rows")
    prompts = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("Expected a nonempty interleaved prompt row")
        for part in row:
            if isinstance(part, Tensor):
                if (part.device.type != "cpu" or part.layout != torch.strided or part.ndim != 3
                        or not part.numel() or not (part.is_floating_point() or part.dtype == torch.uint8)):
                    raise ValueError("Expected a nonempty CPU CHW image with floating or uint8 pixels")
                if family in _MASKED and part.dtype == torch.uint8:
                    raise ValueError("Tiled RGB requires a tokenizer. Supply normalized floating images")
                if family in _QWEN and not torch.isfinite(part).all():
                    raise ValueError("Expected finite Qwen pixels")
            elif not isinstance(part, (list, tuple)):
                raise ValueError("Use token lists and CPU CHW images only")
        prompts.append(processor([row], device="cpu"))
    return tuple(prompts)


def _image_tokens(config, prompt):
    """Check each singleton's media before flattening away request boundaries."""
    family, vision = config.model_type, config.vision_config
    pixels = prompt["pixel_values"]
    if not pixels.is_floating_point() or not pixels.numel():
        raise ValueError("Expected nonempty floating pixel_values")
    if family in _QWEN:
        grid = prompt["image_grid_thw"]
        merge = vision.spatial_merge_size
        if (grid.dtype != torch.long or grid.ndim != 2 or grid.size(1) != 3
                or (grid[:, 0] != 1).any() or (grid[:, 1:] <= 0).any() or (grid[:, 1:] % merge).any()
                or pixels.shape != (int(grid.prod(1).sum()), vision.patch_width)):
            raise ValueError("Image patch data disagrees with image_grid_thw")
        return len(pixels) // merge ** 2
    if family in _PIXTRAL:
        stride = config.image_stride
        sizes = image_sizes_for(vision, prompt["image_sizes"], pixels, stride=stride)
        return sum((h // stride) * (w // stride) for h, w in sizes)

    side = vision.image_size[0] if family == "internvl" else vision.image_size
    if pixels.shape[-3:] != (vision.num_channels, side, side):
        raise ValueError("Unexpected image canvas size")
    if family in _MASKED:
        mask = prompt["pixel_attention_mask"]
        if (pixels.ndim != 5 or len(pixels) != 1 or mask.dtype != torch.bool
                or mask.shape != (1, pixels.size(1), side, side)):
            raise ValueError("Expected a singleton image batch and matching pixel_attention_mask")
        return pixels.size(1) * config.image_seq_len
    if family == "llava_next":
        layouts = batch_layouts(config, prompt["image_sizes"])
        if pixels.ndim != 5 or len(pixels) != len(layouts) or pixels.size(1) != max(v.tiles for v in layouts):
            raise ValueError("AnyRes tile dimensions disagree with image_sizes")
        return sum(v.tokens for v in layouts)
    if pixels.ndim != 4:
        raise ValueError("Expected a flat sequence of image tiles")
    return len(pixels) * config.image_seq_length


def _media_keys(family):
    media_keys = {"pixel_values"}
    if family in _QWEN:
        media_keys.add("image_grid_thw")
    elif family in _MASKED:
        media_keys.add("pixel_attention_mask")
    elif family in _PIXTRAL or family == "llava_next":
        media_keys.add("image_sizes")
    return media_keys


def validate_host_prompt(config, prompt):
    """Apply the same singleton checks as collation without repacking tensors.

    The queue has already taken a contiguous CPU snapshot. Keeping its
    exact views avoids constructing an additional full-resolution canvas
    just to hash pixels. Native planners still validate media placement.
    """
    _check_prompt(config, prompt, _media_keys(_family(config)))


def validate_host_tokens(config, prompt):
    """Validate one unpadded row independently of its media representation."""
    if (not isinstance(prompt, dict) or not {"input_ids", "attention_mask"} <= prompt.keys()
            or any(not isinstance(x, Tensor) or x.device.type != "cpu" or x.layout != torch.strided
                   for x in prompt.values())):
        raise ValueError("Expected a CPU processor dictionary with input_ids and attention_mask")
    ids, mask = prompt["input_ids"], prompt["attention_mask"]
    if (ids.ndim != 2 or len(ids) != 1 or not ids.numel() or ids.dtype != torch.long
            or mask.shape != ids.shape or mask.dtype != torch.bool or not mask.all()
            or ((ids < 0) | (ids >= config.vocab_size)).any()):
        raise ValueError("Expected one unpadded prompt with valid token IDs")
    if config.model_type in _QWEN and (ids == config.video_token_id).any():
        raise ValueError("Video inputs are unsupported")
    return ids


def _check_prompt(config, prompt, media_keys):
    ids = validate_host_tokens(config, prompt)
    extra = prompt.keys() - {"input_ids", "attention_mask"}
    if extra and extra != media_keys:
        raise ValueError(f"Expected media fields {sorted(media_keys)}, got {sorted(extra)}")
    expected = _image_tokens(config, prompt) if extra else 0
    if (ids == config.image_token_id).sum() != expected:
        raise ValueError("Image token count disagrees with the media in this prompt")


def _pack_pixels(groups: list[Tensor]) -> Tensor:
    """Join flat media streams, allocating a ragged output canvas only once."""
    shapes = [x.shape[1:] for x in groups]
    if len(set(shapes)) == 1:
        return torch.cat(groups)

    # After validation, only Pixtral height/width or the AnyRes tile count
    # can differ. Copy each group into the leading region of its final slots
    # to avoid materializing another full set of padded images before cat.
    counts = [len(x) for x in groups]
    shape = (sum(counts), *map(max, zip(*shapes, strict=True)))
    dtype = groups[0].dtype
    for x in groups[1:]:
        dtype = torch.promote_types(dtype, x.dtype)
    packed = groups[0].new_zeros(shape, dtype=dtype)
    for target, source in zip(packed.split(counts), groups, strict=True):
        target[tuple(slice(n) for n in source.shape)] = source
    return packed


@torch.no_grad()
def collate_prompts(config, prompts: Sequence[dict[str, Tensor]], *, device) -> dict[str, Tensor]:
    """Right-pad selected singletons in caller order, then transfer the batch.

    Every visible token keeps its singleton column. Only the selected images
    contribute to the output canvas, tile count or patch stream.
    """
    family = _family(config)
    if not isinstance(prompts, Sequence) or not prompts:
        raise ValueError("Select at least one encoded prompt")
    media_keys = _media_keys(family)
    for prompt in prompts:
        _check_prompt(config, prompt, media_keys)

    ids = [p["input_ids"][0] for p in prompts]
    pad = (config.text_config.pad_token_id or 0) if family in _QWEN else config.pad_token_id
    if pad is None and len(set(map(len, ids))) > 1:
        raise ValueError("Set pad_token_id to batch unequal prompt lengths")
    batch = {
        "input_ids": pad_sequence(ids, batch_first=True, padding_value=pad or 0),
        "attention_mask": pad_sequence([p["attention_mask"][0] for p in prompts], batch_first=True),
    }
    images = [p for p in prompts if "pixel_values" in p]
    if images and family in _MASKED:
        # Text-only rows still own a row of empty image slots and pixel masks.
        for key in media_keys:
            empty = images[0][key][0, :0]
            slots = [p[key][0] if key in p else empty for p in prompts]
            batch[key] = pad_sequence(slots, batch_first=True)
    elif images:
        batch["pixel_values"] = _pack_pixels([p["pixel_values"] for p in images])
        for key in media_keys - {"pixel_values"}:
            batch[key] = torch.cat([p[key] for p in images])
    return {key: value.to(device=device) for key, value in batch.items()}


def kv_bytes_per_token(model) -> int:
    """Dense GQA key and value payload for one physical slot across all layers."""
    config = model.config
    if config.model_type not in DENSE_FAMILIES or config.model_type not in PREFILL_FAMILIES:
        raise ValueError("Expected a supported dense visual decoder")
    text = config.text_config
    if ("sliding_attention" in getattr(text, "layer_types", ())
            and getattr(text, "separate_cache_layers", True)):
        raise ValueError("Physically trimmed sliding windows need a different prefill budget")
    weight = model.embedding.weight
    if weight.device.type not in ("cpu", "cuda") or not weight.is_floating_point():
        raise ValueError("Use floating-point embeddings on CPU or CUDA")
    return 2 * text.num_hidden_layers * text.num_key_value_heads * text.head_dim * weight.element_size()
