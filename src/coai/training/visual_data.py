"""Stream local pretokenized prompts, ordered visual inputs and supervised answers.

https://huggingface.co/docs/safetensors/en/api/torch
https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open
https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/preprocessor_config.json
https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/preprocessor_config.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/preprocessor_config.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/video_preprocessor_config.json
"""

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import stat

import torch
from torch import Tensor

from ..models.vision_language.internvl import InternVLProcessor
from ..models.vision_language.llava import LlavaProcessor
from ..models.vision_language.llava_next import LlavaNextProcessor
from ..models.vision_language.llava_next_video import LlavaNextVideoProcessor
from ..models.vision_language.llama4_vl import Llama4Processor
from ..models.vision_language.llava_next.anyres import image_layout
from ..models.vision_language.mistral3 import Mistral3Processor
from ..models.vision_language.ministral3 import Ministral3Processor
from ..models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor, Video
from ..models.vision_language.smolvlm import SmolVLMProcessor
from .recipe import TrainingRecipe
from .scales import get_scale


_PROCESSORS = {
    "internvl": InternVLProcessor, "llava": LlavaProcessor, "llava_next": LlavaNextProcessor,
    "llava_next_video": LlavaNextVideoProcessor,
    "llama4": Llama4Processor,
    "mistral3": Mistral3Processor, "smolvlm": SmolVLMProcessor, "qwen3_5_moe": Qwen3_5MoeProcessor,
    "ministral3_vl": Ministral3Processor,
}
_MAX_LINE = 4 << 20
_MAX_FILE = 256 << 20
_MAX_PIXELS = 1 << 24
_MAX_ROW_PIXELS = 1 << 25
_FORMATS = {".png": "PNG", ".jpeg": "JPEG", ".jpg": "JPEG"}


@dataclass(frozen=True)
class _Media:
    paths: tuple[str, ...]
    video: bool
    stacked: bool
    timestamps: list[list[int]] | None


@dataclass(frozen=True)
class _Row:
    line: int
    parts: list[list[int] | _Media]
    answer: list[int]


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _ids(value, name):
    if not isinstance(value, list) or not value or any(type(i) is not int or i < 0 for i in value):
        raise ValueError(f"Expected nonempty {name} token IDs")
    return value


def _media(part):
    if not isinstance(part, dict) or set(part) not in ({"image"}, {"frames"}, {"frames", "timestamps"}):
        raise ValueError("Expected a token list, image or frames with optional timestamps")
    video = "frames" in part
    source = part["frames" if video else "image"]
    stacked = video and isinstance(source, str)
    paths = source if video and not stacked else [source]
    if not isinstance(paths, list) or not paths:
        raise ValueError("Expected a nonempty list of frames or a TCHW safetensors file")
    for name in paths:
        # Use portable relative names, even when parsing a Windows manifest on Linux.
        if (not isinstance(name, str) or not name or any(c in name for c in ("\\", ":", "\0"))
                or any(not p or p.endswith((" ", ".")) for p in name.split("/"))
                or (os.path.isreserved(name) if hasattr(os.path, "isreserved") else PureWindowsPath(name).is_reserved())):
            raise ValueError("Media paths must be rooted locally using relative names and forward slashes")
        suffix = Path(name).suffix.lower()
        if suffix != ".safetensors" and (stacked or suffix not in _FORMATS):
            raise ValueError("Use PNG, JPEG or safetensors, with safetensors required for a TCHW file")
    stamps = part.get("timestamps")
    if "timestamps" in part:
        if not isinstance(stamps, list) or not stamps:
            raise ValueError("Expected one timestamp token list per temporal patch")
        for stamp in stamps:
            _ids(stamp, "timestamp")
    return _Media(tuple(paths), video, stacked, stamps)


def _parse(raw, line):
    row = json.loads(raw.decode("utf-8-sig" if line == 1 else "utf-8"), object_pairs_hook=_object)
    if not isinstance(row, dict) or set(row) != {"parts", "answer"}:
        raise ValueError("Expected exactly parts and answer")
    if not isinstance(row["parts"], list) or not row["parts"]:
        raise ValueError("Expected nonempty prompt parts")
    parts = [_ids(part, "text") if isinstance(part, list) else _media(part) for part in row["parts"]]
    return _Row(line, parts, _ids(row["answer"], "answer"))


def _manifest(path: str | Path) -> Path:
    path = Path(path)
    if PureWindowsPath(path).drive.startswith("\\") or not path.is_file() or path.is_symlink():
        raise ValueError("Expected a local regular JSONL file")
    return path.resolve(strict=True)


def _asset(root: Path, name: str) -> Path:
    # Reject links and Windows junctions at every component before opening.
    # As with checkpoint restore, the dataset tree must stay fixed during use.
    path = root
    for component in name.split("/"):
        path = path / component
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or (os.name == "nt" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Media links and reparse points are unsupported: {name}")
    if not stat.S_ISREG(info.st_mode) or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError(f"Expected a regular file inside the dataset root: {name}")
    if info.st_size > _MAX_FILE:
        raise ValueError(f"Media file exceeds {_MAX_FILE} bytes: {name}")
    return path


def _rows(path: Path, digest=None) -> Iterator[_Row]:
    with path.open("rb") as stream:
        for line, raw in enumerate(iter(lambda: stream.readline(_MAX_LINE + 1), b""), 1):
            try:
                if len(raw) > _MAX_LINE:
                    raise ValueError(f"Line exceeds {_MAX_LINE} bytes")
                if digest is not None:
                    digest.update(b"L" + hashlib.sha256(raw).digest())
                if not raw.strip():
                    continue
                row = _parse(raw, line)
                if digest is not None:
                    for part in row.parts:
                        if isinstance(part, _Media):
                            for name in part.paths:
                                media = hashlib.sha256()
                                with _asset(path.parent, name).open("rb") as handle:
                                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                                        media.update(chunk)
                                digest.update(b"M" + media.digest())
            except (ValueError, OSError, RecursionError) as exc:
                raise ValueError(f"{path} line {line}: {exc}") from exc
            yield row


def visual_data_id(path: str | Path) -> str:
    """Hash the complete manifest and all media bytes in encounter order.

    Fixed-length, tagged digests distinguish line boundaries from file
    boundaries. The same immutable tree can be relocated between runs.
    """
    digest = hashlib.sha256(b"coai.visual_data.v1\0")
    for _ in _rows(_manifest(path), digest):
        pass
    return digest.hexdigest()


def _tensor(path: Path, stacked: bool):
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as exc:
        raise ImportError("Install coai-core[weights] to read safetensors media") from exc
    try:
        with safe_open(str(path), framework="pt", device="cpu") as archive:
            if archive.keys() != ["pixels"]:
                raise ValueError("Expected exactly one safetensors entry named pixels")
            shape = archive.get_slice("pixels").get_shape()
            if len(shape) != (4 if stacked else 3) or min(shape) < 1 or shape[-3] != 3:
                raise ValueError("Expected nonempty RGB " + ("TCHW" if stacked else "CHW"))
            if shape[-2] * shape[-1] > _MAX_PIXELS:
                raise ValueError("Image exceeds the pixel limit")
            pixels = archive.get_tensor("pixels")
    except SafetensorError as exc:
        raise ValueError(f"Invalid safetensors media {path.name}") from exc
    if pixels.dtype != torch.float32 or not pixels.isfinite().all():
        raise ValueError("Expected finite normalized float32 pixels")
    return pixels


def _rgb(path: Path, config):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install coai-core[vision] to read PNG and JPEG media") from exc
    try:
        with Image.open(path, formats=[_FORMATS[path.suffix.lower()]]) as image:
            w, h = image.size
            if w * h > _MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Expected one still image within the pixel limit")
            # LLaVA resizes the short side before center cropping. Bound that
            # intermediate allocation even for a very thin source image.
            if config.model_type == "llava":
                side = config.vision_config.image_size
                if side * side * max(h, w) > _MAX_PIXELS * min(h, w):
                    raise ValueError("LLaVA resize exceeds the pixel limit")
            data = bytearray(image.convert("RGB").tobytes())
    except (Image.DecompressionBombError, OSError) as exc:
        raise ValueError(f"Invalid or oversized RGB image {path.name}") from exc
    pixels = torch.frombuffer(data, dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1)
    if config.model_type == "qwen3_5_moe":
        # Qwen's native patchifier expects caller-normalized merge-aligned pixels.
        return pixels.float().div_(127.5).sub_(1)
    return pixels


def _load(part: _Media, root: Path, config, remaining: int) -> tuple[Tensor, int]:
    frames = []
    count = 0
    for name in part.paths:
        path = _asset(root, name)
        value = _tensor(path, part.stacked) if path.suffix.lower() == ".safetensors" else _rgb(path, config)
        count += value.numel() // 3
        if count > remaining:
            raise ValueError(f"Row exceeds {_MAX_ROW_PIXELS} input pixels")
        if frames and (frames[0].shape != value.shape or frames[0].dtype != value.dtype):
            raise ValueError("Ordered frames must have matching shapes and dtypes")
        frames.append(value)
    pixels = torch.stack(frames) if part.video and not part.stacked else frames[0]
    return pixels, count


def _visual_part(part: _Media, pixels: Tensor, config) -> tuple[Tensor | Video, int]:
    """Return the native processor input and its expanded token budget."""
    time = len(pixels) if part.video else 1
    if config.model_type == "qwen3_5_moe":
        vision = config.vision_config
        h, w = pixels.shape[-2:]
        cell = vision.patch_size * vision.spatial_merge_size
        if h % cell or w % cell:
            raise ValueError(f"Qwen height and width must be multiples of {cell} for complete merge cells")
        temporal = vision.temporal_patch_size
        groups = (time + temporal - 1) // temporal
        width = groups * (2 + (h // cell) * (w // cell))
        if part.timestamps is not None:
            if len(part.timestamps) != groups:
                raise ValueError("Supply one timestamp per temporal patch")
            width += sum(map(len, part.timestamps))
        return (Video(pixels, part.timestamps) if part.video else pixels), width

    if part.timestamps is not None:
        raise ValueError("Timestamp token lists are supported only by Qwen video")
    if config.model_type == "smolvlm":
        # Raw CHW invokes tagged still-image tiling. A one-frame stack
        # selects the native tokenizer-free single-view path instead.
        if pixels.dtype == torch.uint8 and not part.video:
            pixels = pixels.unsqueeze(0)
        return pixels, time * config.image_seq_len
    if config.model_type == "llava_next_video" and part.video:
        # A TCHW stack is one pooled clip, even when it contains a single
        # frame. Bound the intermediate short-side resize before allocating
        # a batched float buffer for extreme aspect ratios or long videos.
        height, width = pixels.shape[-2:]
        side = config.vision_config.image_size
        if time * side * side * max(height, width) > _MAX_ROW_PIXELS * min(height, width):
            raise ValueError("Video frame resize exceeds the row pixel limit")
        return pixels, time * config.video_tokens_per_frame
    if config.model_type in ("llava_next", "llava_next_video"):
        # Count the global CLIP view and row separators as well as the
        # unpadded detail map. Tiles depend on the original aspect ratio.
        layout = image_layout(config, *pixels.shape[-2:])
        return pixels, time * layout.tokens
    return pixels, time * config.image_seq_length


def _still_frames(processor, pixels, video):
    """Expand frames into individual images for processors with a CHW contract."""
    config = processor.config
    for image in pixels if video else (pixels,):
        if config.model_type == "llama4":
            # One X/Y marker per detail tile. The overview always has
            # BOI, the image separator and EOI even on a single-tile grid.
            rows, columns = processor.tile_grid(*image.shape[-2:])
            tiles = rows * columns
            detail = tiles * (config.image_seq_length + 1) if tiles > 1 else 0
            yield image, 3 + config.image_seq_length + detail
        elif config.model_type == "internvl":
            # InternVL normalizes after tiling, including a final thumbnail.
            cols, rows = processor.grid(*image.shape[-2:])
            tiles = cols * rows
            tiles += int(tiles > 1 and processor.use_thumbnail)
            yield image, 2 + tiles * config.image_seq_length
        else:
            # Mistral3 accepts these normalized pixels unchanged. Count
            # a delimiter for every merged row, including the last row.
            normalized = processor._image(image)
            height, width = normalized.shape[-2:]
            stride = config.image_stride
            yield normalized, (height // stride) * (width // stride + 1)


def _prepare(row: _Row, root: Path, processor, limit: int):
    """Bound the expanded sequence before constructing large processor outputs."""
    config = processor.config
    pieces = []
    remaining = _MAX_ROW_PIXELS
    width = len(row.answer)
    for part in row.parts:
        if isinstance(part, list):
            pieces.append(part)
            width += len(part)
        else:
            # Even a one-cell temporal group uses two delimiters plus a marker.
            if len(part.paths) > limit:
                raise ValueError(f"Too many frames for sequence_length {limit}")
            pixels, count = _load(part, root, config, remaining)
            remaining -= count
            if config.model_type in ("internvl", "mistral3", "ministral3_vl", "llama4"):
                if part.timestamps is not None:
                    raise ValueError("Timestamp token lists are supported only by Qwen video")
                for image, size in _still_frames(processor, pixels, part.video):
                    pieces.append(image)
                    width += size
                    if width > limit:
                        raise ValueError(f"Expanded example exceeds sequence_length {limit}")
            else:
                piece, size = _visual_part(part, pixels, config)
                pieces.append(piece)
                width += size
        if width > limit:
            raise ValueError(f"Expanded example exceeds sequence_length {limit}")
    return pieces


def _batch(rows, path, processor, limit):
    prompts = []
    for row in rows:
        try:
            prompts.append(_prepare(row, path.parent, processor, limit))
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{path} line {row.line}: {exc}") from exc
    try:
        batch = processor(prompts, answers=[row.answer for row in rows])
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{path} lines {[row.line for row in rows]}: {exc}") from exc
    if batch["input_ids"].size(1) > limit:
        raise ValueError(f"Processor output exceeds sequence_length {limit}")
    return batch


def visual_updates(
    path: str | Path, recipe: TrainingRecipe, *, rank: int = 0, world_size: int = 1, start_step: int = 0,
) -> Iterator[tuple[dict[str, Tensor], ...]]:
    """Yield complete rank-local updates in the same order as token_updates.

    Read the common manifest in order. Only decode media belonging to this
    rank after the resume boundary. A partial global update never reaches
    RecipeTrainer.step. The caller supplies the same immutable tree on all ranks.
    """
    if (any(type(n) is not int for n in (rank, world_size, start_step))
            or not 0 <= rank < world_size or not 0 <= start_step <= recipe.total_steps):
        raise ValueError("Invalid data rank, world size or resume step")
    config = get_scale(recipe.model).config()
    if config.model_type not in _PROCESSORS:
        raise ValueError(f"Unsupported visual dataset family {config.model_type}")
    processor = _PROCESSORS[config.model_type](config)
    path = _manifest(path)
    records = _rows(path)
    micro = recipe.micro_batch_size
    size = micro * world_size * recipe.accumulation_steps
    for step in range(recipe.total_steps):
        local = []
        for slot in range(size):
            row = next(records, None)
            if row is None:
                raise ValueError(f"Update {step} needs {size} examples, got {slot}")
            if step >= start_step and slot // micro % world_size == rank:
                local.append(row)
        if local:
            yield tuple(_batch(local[i:i + micro], path, processor, recipe.sequence_length)
                        for i in range(0, len(local), micro))
