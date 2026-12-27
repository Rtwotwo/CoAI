"""Encode native LLaVA prompts once on the host and batch selected rows.

https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/llava/processing_llava.py
https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/llava_next/processing_llava_next.py
https://github.com/Rtwotwo/CoAI/blob/main/src/coai/models/vision_language/llava_next_video/processing_llava_next_video.py
"""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..generation.prefill_inputs import _pack_pixels
from ..models import LlavaNextProcessor, LlavaNextVideoProcessor, LlavaProcessor
from ..models.vision_language.llava_next_video.video import video_groups


class _MixedRow(dict):
    """Native fields plus private copies of occurrences narrowed by row padding."""

    __slots__ = ("originals",)


class _KeepPrecision:
    """Observe native views before pad_sequence casts them to the first dtype.

    A different row can supply the first image or video after selection.
    Keep only occurrences that cannot be recovered from the singleton.
    """

    def __call__(self, rows, **kwargs):
        self._streams = {}
        self._originals = {}
        prompt = super().__call__(rows, **kwargs)
        if self._originals:
            prompt = _MixedRow(prompt)
            prompt.originals = self._originals
        return prompt

    def _record(self, key, pixels):
        dtype, index = self._streams.get(key, (pixels.dtype, 0))
        self._streams[key] = dtype, index + 1
        if torch.promote_types(dtype, pixels.dtype) != dtype:
            # A normalized video crop can still share the caller's storage.
            self._originals[key, index] = pixels.detach().clone()

    def _views(self, image):
        pixels, layout = super()._views(image)
        self._record("pixel_values", pixels)
        return pixels, layout


class _NextProcessor(_KeepPrecision, LlavaNextProcessor):
    pass


class _VideoProcessor(_KeepPrecision, LlavaNextVideoProcessor):
    def preprocess_video(self, frames):
        clip = super().preprocess_video(frames)
        self._record("pixel_values_videos", clip)
        return clip


_PROCESSORS = {
    "llava": LlavaProcessor,
    "llava_next": _NextProcessor,
    "llava_next_video": _VideoProcessor,
}


def _family(config):
    family = getattr(config, "model_type", None)
    if family not in _PROCESSORS:
        raise ValueError(f"Unsupported LLaVA model_type {family!r}")
    return family


@torch.no_grad()
def encode_llava_rows(config, rows: Sequence) -> tuple[dict[str, Tensor], ...]:
    """Return unpadded CPU singletons with native token expansion and pixel storage."""
    family = _family(config)
    if not isinstance(rows, Sequence) or not rows:
        raise ValueError("Expected a nonempty sequence of prompt rows")
    processor = _PROCESSORS[family](config)
    ranks = (3, 4) if family == "llava_next_video" else (3,)
    prompts = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("Expected a nonempty interleaved prompt row")
        for part in row:
            if isinstance(part, Tensor):
                if part.device.type != "cpu" or part.layout != torch.strided or part.ndim not in ranks:
                    raise ValueError("Expected CPU CHW images or, for LLaVA-NeXT-Video, TCHW clips")
            elif not isinstance(part, (list, tuple)):
                raise ValueError("Use token lists and CPU pixel tensors")
        # The native processors validate IDs and pixels. Their stack/pad_sequence
        # operations own the pixels even when preprocessing returns a crop view.
        prompts.append(processor([row], device="cpu"))
    return tuple(prompts)


def _occurrences(prompts, key):
    """Recover ordered views, including adjacent clips with identical markers."""
    views = []
    for prompt in prompts:
        if key not in prompt:
            continue
        group = prompt[key]
        if key == "pixel_values_videos":
            # Equal-length clips have no counts. Their frame axis gives the length.
            group = video_groups(group, prompt.get("video_frame_counts"))
        if isinstance(prompt, _MixedRow):
            group = [prompt.originals.get((key, i), view) for i, view in enumerate(group)]
        views.extend(group)
    return views


@torch.no_grad()
def collate_llava_rows(config, prompts: Sequence[dict[str, Tensor]], *, device,
                       padding_side="right") -> dict[str, Tensor]:
    """Pad and transfer a selection of encode_llava_rows outputs in caller order."""
    family = _family(config)
    if not isinstance(prompts, Sequence) or not prompts:
        raise ValueError("Select at least one encoded prompt")
    if padding_side not in ("left", "right"):
        raise ValueError("Choose left or right padding")

    rows = [p["input_ids"][0] for p in prompts]
    width = max(map(len, rows))
    pad = config.pad_token_id
    if pad is None and any(len(row) != width for row in rows):
        raise ValueError("Set pad_token_id to batch unequal prompt lengths")

    # A pad ID inside a prompt is visible. Older torch versions also lack
    # the padding_side argument to pad_sequence.
    ids = rows[0].new_full((len(rows), width), pad or 0)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for index, row in enumerate(rows):
        slots = slice(-len(row), None) if padding_side == "left" else slice(len(row))
        ids[index, slots] = row
        mask[index, slots] = True
    batch = {"input_ids": ids, "attention_mask": mask}

    if family == "llava":
        images = [p["pixel_values"] for p in prompts if "pixel_values" in p]
        if images:
            batch["pixel_values"] = _pack_pixels(images)
    else:
        images = _occurrences(prompts, "pixel_values")
        if images:
            batch["image_sizes"] = torch.cat([p["image_sizes"] for p in prompts if "image_sizes" in p])
            batch["pixel_values"] = pad_sequence(images, batch_first=True)

    clips = _occurrences(prompts, "pixel_values_videos")
    if clips:
        batch["pixel_values_videos"] = pad_sequence(clips, batch_first=True)
        counts = list(map(len, clips))
        if min(counts) != max(counts):
            batch["video_frame_counts"] = torch.tensor(counts, device="cpu")
    return {key: value.to(device=device) for key, value in batch.items()}
