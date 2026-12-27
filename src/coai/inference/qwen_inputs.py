"""Encode native Qwen-VL rows once and regroup their packed patches on the host.

Qwen2.5-VL attaches a time interval to each clip. Qwen3-VL instead puts
timestamp tokens before individual temporal groups in the text stream.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
"""

from collections.abc import Sequence
from numbers import Real

import torch
from torch import Tensor

from ..models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video as Qwen25Video
from ..models.vision_language.qwen2_5_vl.position import parse_media as parse_qwen25
from ..models.vision_language.qwen3_vl import Qwen3VLProcessor, Video as Qwen3Video
from ..models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor
from ..models.vision_language.qwen3_5_vl import Qwen3_5Processor
from ..models.vision_language.qwen3_vl.position import parse_media as parse_qwen3, read_grid


_PROCESSORS = {
    "qwen2_5_vl": (Qwen2_5_VLProcessor, Qwen25Video),
    "qwen3_vl": (Qwen3VLProcessor, Qwen3Video),
    "qwen3_5": (Qwen3_5Processor, Qwen3Video),
    "qwen3_5_moe": (Qwen3_5MoeProcessor, Qwen3Video),
}
_STREAMS = (("image_grid_thw", "pixel_values"), ("video_grid_thw", "pixel_values_videos"))


def _family(config):
    family = getattr(config, "model_type", None)
    if family not in _PROCESSORS:
        raise ValueError(f"Unsupported Qwen model_type {family!r}")
    return family


def _sequence(value):
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _check_media(part, vision, video_type, text):
    video = isinstance(part, video_type)
    pixels = part.frames if video else part
    if (not isinstance(pixels, Tensor) or pixels.device.type != "cpu" or pixels.layout != torch.strided
            or pixels.is_nested or pixels.ndim != (4 if video else 3) or not pixels.numel()
            or not pixels.is_floating_point()):
        raise ValueError("Expected a floating CPU CHW image or a matching Video with TCHW frames")
    channels, height, width = pixels.shape[-3:]
    cell = vision.patch_size * vision.spatial_merge_size
    if channels != vision.in_channels or height % cell or width % cell:
        raise ValueError("Image channels and spatial dimensions must fit complete merge cells")

    if isinstance(part, Qwen25Video):
        seconds = part.seconds_per_grid_ts
        if (isinstance(seconds, bool) or not isinstance(seconds, Real)
                or not 0 <= seconds <= torch.finfo(torch.float32).max):
            raise ValueError("Expected a finite nonnegative float32 interval per video")
    elif isinstance(part, Qwen3Video) and part.timestamps is not None:
        groups = (len(pixels) + vision.temporal_patch_size - 1) // vision.temporal_patch_size
        if not _sequence(part.timestamps) or len(part.timestamps) != groups:
            raise ValueError("Supply one timestamp per temporal patch")
        for stamp in part.timestamps:
            if not _sequence(stamp):
                raise ValueError("Expected token sequences for video timestamps")
            text(stamp)
    if not torch.isfinite(pixels).all():
        raise ValueError("Expected finite Qwen pixels")


@torch.no_grad()
def encode_qwen_rows(config, rows: Sequence) -> tuple[dict[str, Tensor], ...]:
    """Validate the entire selection before patchifying any image or clip."""
    processor_type, video_type = _PROCESSORS[_family(config)]
    if not _sequence(rows) or not rows:
        raise ValueError("Expected a nonempty sequence of prompt rows")
    processor = processor_type(config)
    text = processor._text if video_type is Qwen25Video else processor._tokens
    for row in rows:
        if not _sequence(row) or not row:
            raise ValueError("Expected a nonempty interleaved prompt row")
        visible = False
        for part in row:
            if _sequence(part):
                visible |= bool(text(part))
            else:
                _check_media(part, config.vision_config, video_type, text)
                visible = True
        if not visible:
            raise ValueError("Empty prompt row")

    # Native processors allocate IDs, masks and metadata and cat each patch
    # stream even for a single item, so no caller storage survives encoding.
    return tuple(processor([row], device="cpu") for row in rows)


def _check_prompt(config, prompt):
    """Check row boundaries before joining the two independent media streams."""
    fields = {"input_ids", "attention_mask"}
    if (not isinstance(prompt, dict) or not fields <= prompt.keys()
            or any(not isinstance(x, Tensor) or x.device.type != "cpu" or x.layout != torch.strided
                   or x.is_nested for x in prompt.values())):
        raise ValueError("Expected a CPU prompt dictionary with input_ids and attention_mask")
    ids, mask = prompt["input_ids"], prompt["attention_mask"]
    if (ids.ndim != 2 or len(ids) != 1 or not ids.numel() or ids.dtype != torch.long
            or mask.shape != ids.shape or mask.dtype != torch.bool or not mask.all()
            or ((ids < 0) | (ids >= config.vocab_size)).any()):
        raise ValueError("Expected one unpadded prompt with valid token IDs")

    vision = config.vision_config
    grids = []
    for key, name in _STREAMS:
        grid = read_grid(prompt.get(key), vision.spatial_merge_size, image=key == "image_grid_thw")
        grids.append(grid)
        if grid:
            fields.update((key, name))
            pixels = prompt.get(name)
            count = sum(t * h * w for t, h, w in grid)
            if pixels is None or not pixels.is_floating_point() or pixels.shape != (count, vision.patch_width):
                raise ValueError(f"Packed {name} disagrees with {key}")

    if config.model_type == "qwen2_5_vl":
        if grids[1]:
            fields.add("second_per_grid_ts")
        parse_qwen25(config, ids.tolist(), *grids, prompt.get("second_per_grid_ts"))
    else:
        parse_qwen3(config, ids.tolist(), *grids)
    if prompt.keys() != fields:
        raise ValueError(f"Expected native Qwen prompt fields {sorted(fields)}")


@torch.no_grad()
def collate_qwen_rows(config, prompts: Sequence[dict[str, Tensor]], *, device,
                      padding_side: str = "left") -> dict[str, Tensor]:
    """Pad selected singletons and transfer the packed batch in caller order."""
    _family(config)
    if not _sequence(prompts) or not prompts:
        raise ValueError("Select at least one encoded prompt")
    if padding_side not in ("left", "right"):
        raise ValueError("Choose left or right padding")
    for prompt in prompts:
        _check_prompt(config, prompt)

    rows = [p["input_ids"][0] for p in prompts]
    width = max(map(len, rows))
    ids = rows[0].new_full((len(rows), width), config.text_config.pad_token_id or 0)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for index, row in enumerate(rows):
        # An ordinary text or timestamp token may itself equal the pad ID.
        start = width - len(row) if padding_side == "left" else 0
        ids[index, start:start + len(row)] = row
        mask[index, start:start + len(row)] = True
    batch = {"input_ids": ids, "attention_mask": mask}

    # Native cat promotes each modality independently, including mixed dtypes
    # within a singleton. Selecting a row twice repeats all its occurrences.
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"):
        values = [p[key] for p in prompts if key in p]
        if values:
            batch[key] = torch.cat(values)
    return {key: value.to(device=device) for key, value in batch.items()}
