"""Decoded RGB clips, sampled timestamps and native SmolVLM2 chat batches.

https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/main/preprocessor_config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/preprocessor_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/video_processing_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/processing_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/image_processing_smolvlm_fast.py
"""

from dataclasses import dataclass
from datetime import timedelta
import math

import torch
from torch import Tensor

from ..idefics3.processing_idefics3 import Idefics3Views
from .configuration_smolvlm import SmolVLMConfig
from .processing_smolvlm import SmolVLMProcessor


def _positive(value, name):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _frame_count(n: int) -> str:
    """English num2words spelling over the released one-to-64 frame range."""
    small = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
             "fourteen fifteen sixteen seventeen eighteen nineteen").split()
    if n < 20:
        return small[n]
    tens, units = divmod(n, 10)
    name = ("twenty", "thirty", "forty", "fifty", "sixty")[tens - 2]
    return name + ("-" + small[units] if units else "")


@dataclass(frozen=True)
class SmolVLMVideoClip:
    """Normalized sampled TCHW frames and their positions in the source video."""

    frames: Tensor
    fps: float
    total_num_frames: int
    frames_indices: tuple[int, ...]
    duration: float | None

    def __post_init__(self):
        _positive(self.fps, "Source fps")
        if self.duration is not None:
            _positive(self.duration, "Duration")
        ids = self.frames_indices
        if (type(self.total_num_frames) is not int or not 1 <= len(ids) <= 64
                or any(type(i) is not int or not 0 <= i < self.total_num_frames for i in ids)
                or any(a >= b for a, b in zip(ids, ids[1:]))):
            raise ValueError("Provide 1 to 64 strictly increasing frame indices within the source")
        if (not isinstance(self.frames, Tensor) or self.frames.ndim != 4 or not self.frames.is_floating_point()
                or len(self.frames) != len(ids) or not self.frames.numel()):
            raise ValueError("Provide one normalized TCHW frame per source index")

    @property
    def timestamps(self) -> tuple[float, ...]:
        return tuple(i / self.fps for i in self.frames_indices)

    @property
    def intro(self) -> str:
        seconds = self.timestamps[-1] if self.duration is None else self.duration
        length = timedelta(seconds=int(seconds))
        return (f"You are provided the following series of {_frame_count(len(self.frames))} "
                f"frames from a {length} [H:MM:SS] video.\n")


class SmolVLMVideoProcessor(SmolVLMProcessor):
    """Build offline batches from text, still images and timestamped clips.

    Use clip() to prepare a decoded TCHW video. Pass its result as a single
    row item. Calling the processor directly preserves caller-supplied chat
    syntax. chat() supplies the one-turn video template and optional answers.
    """

    def __init__(
        self, config: SmolVLMConfig, tokenizer=None, *, target_fps: float = 1.0,
        max_frames: int = 64, skip_secs: float = 1.0, longest_edge: int | None = None,
    ):
        super().__init__(config, tokenizer, longest_edge=longest_edge)
        self.target_fps = _positive(target_fps, "Target fps")
        if type(max_frames) is not int or not 1 <= max_frames <= 64:
            raise ValueError("max_frames must be between 1 and 64")
        if type(skip_secs) not in (int, float) or not 0 <= skip_secs < math.inf:
            raise ValueError("skip_secs must be finite and nonnegative")
        self.max_frames = max_frames
        self.skip_secs = skip_secs

    def sample_indices(self, total_num_frames: int, *, fps: float, duration: float | None = None) -> tuple[int, ...]:
        """Match the inclusive linspace and duplicate removal in Transformers 4.57.3."""
        if type(total_num_frames) is not int or total_num_frames < 1:
            raise ValueError("Expected a positive source frame count")
        fps = _positive(fps, "Source fps")
        seconds = total_num_frames / fps if duration is None else _positive(duration, "Duration")
        count = max(1, min(self.max_frames, round(seconds * self.target_fps)))
        first, last = 0, total_num_frames - 1
        # The reference threshold multiplies the frame budget by target fps.
        if self.skip_secs and seconds - 2 * self.skip_secs > self.max_frames * self.target_fps:
            trim = self.skip_secs * fps
            first, last = int(trim), min(last, int(total_num_frames - trim))
            if first >= last:
                first, last = 0, total_num_frames - 1
        if count == 1:
            return (first,)
        step = (last - first) / (count - 1)
        indices = [int(first + i * step) for i in range(count - 1)]
        return tuple(dict.fromkeys([*indices, last]))

    def clip(
        self, frames: Tensor, *, fps: float | None = None, duration: float | None = None,
        frames_indices=None, total_num_frames: int | None = None, do_sample_frames: bool = True,
    ) -> SmolVLMVideoClip:
        """Sample decoded frames or preserve already selected source indices.

        fps is the original frame rate. A full stack implies duration T / fps
        when duration is absent. For pre-sampled frames, missing duration
        falls back to the final timestamp as in the upstream prompt builder.
        """
        if (not isinstance(frames, Tensor) or frames.ndim != 4 or not frames.numel()
                or frames.size(1) != 3 or not (frames.dtype == torch.uint8 or frames.is_floating_point())):
            raise ValueError("Expected nonempty RGB [time, 3, height, width] bytes or normalized floats")
        if frames_indices is None and do_sample_frames:
            fps = _positive(fps, "Source fps")
            if total_num_frames is not None and total_num_frames != len(frames):
                raise ValueError("Sampling requires the full source video")
            total_num_frames = len(frames)
            duration = len(frames) / fps if duration is None else duration
            ids = self.sample_indices(len(frames), fps=fps, duration=duration)
            frames = frames.index_select(0, torch.tensor(ids, device=frames.device))
        else:
            fps = 24.0 if fps is None else _positive(fps, "Source fps")
            ids = tuple(range(len(frames))) if frames_indices is None else tuple(frames_indices)
            if len(ids) != len(frames) or any(type(i) is not int for i in ids):
                raise ValueError("Expected one integer source index per pre-sampled frame")
            if total_num_frames is None:
                total_num_frames = ids[-1] + 1
        if len(frames) > 64:
            raise ValueError("Pre-sampled clips support at most 64 frames")
        if frames.dtype == torch.uint8:
            frames = self._frames(frames)
        elif max(frames.shape[-2:]) > self.side:
            raise ValueError("Normalized frames must fit a single vision canvas")
        return SmolVLMVideoClip(frames, fps, total_num_frames, ids, duration)

    def _rgb(self, image: Tensor) -> Idefics3Views:
        """Torch-only fast image path for stills interleaved with video frames."""
        if image.size(0) != 3:
            raise ValueError("Expected a three-channel RGB image")

        side = self.side
        pixels = self._resize_longest_edge(image[None])
        h, w = pixels.shape[-2:]
        ratio = w / h
        major = math.ceil(max(h, w) / side)
        minor = int(major * side / ratio) if ratio >= 1 else int(major * side * ratio)
        minor = max(1, math.ceil(minor / side))
        rows, columns = (minor, major) if w >= h else (major, minor)
        aligned = self._resize_rgb(pixels, (rows * side, columns * side))
        global_view = self._resize_rgb(aligned, (side, side))
        if rows * columns > 1:
            tiles = aligned[0].unfold(1, side, side).unfold(2, side, side)
            detail = tiles.permute(1, 2, 0, 3, 4).flatten(0, 1)
            pixels = torch.cat((detail, global_view))
        else:
            rows = columns = 0
            pixels = global_view
        mask = pixels.new_ones((len(pixels), side, side), dtype=torch.bool)
        return Idefics3Views(pixels.float() / 127.5 - 1.0, mask, rows, columns)

    def _expand(self, row):
        for part in row:
            if isinstance(part, SmolVLMVideoClip):
                yield part.intro
                yield from self.video(part.frames, timestamps=part.timestamps)
                yield "\n\n"
            elif isinstance(part, Tensor) and part.ndim == 4:
                raise ValueError("Prepare a TCHW video with clip() to retain its timing")
            else:
                yield part

    def _parts(self, row):
        # Merge adjacent text before BPE, especially the space after "User:"
        # and the newlines joining frame labels, questions and chat delimiters.
        pending = []
        for part in self._expand(row):
            if isinstance(part, str):
                pending.append(part)
                continue
            if pending:
                yield "".join(pending)
                pending.clear()
            yield part
        if pending:
            yield "".join(pending)

    def chat(self, rows, *, answers=None, device=None):
        """Pack a user turn per row. Supervise only the assistant continuation."""
        prompts = []
        for row in rows:
            if not row:
                raise ValueError("A chat row requires user content")
            first_is_image = isinstance(row[0], Tensor) and row[0].ndim == 3
            prefix = "<|im_start|>User:" + ("" if first_is_image else " ")
            prompts.append([prefix, *row, "<end_of_utterance>\nAssistant:"])
        if answers is not None:
            if any(not isinstance(answer, str) or not answer for answer in answers):
                raise ValueError("Expected nonempty text answers")
            answers = [" " + answer + "<end_of_utterance>\n" for answer in answers]
        return self(prompts, answers=answers, device=device)
