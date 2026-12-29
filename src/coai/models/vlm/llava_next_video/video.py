"""Frame-local spatial pooling and clip boundaries for LLaVA-NeXT-Video.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
"""

import torch
from torch import Tensor, nn

from ..llava.vision import SpatialPatchProjection
from .configuration_llava_next_video import LlavaNextVideoConfig


class LlavaNextVideoPooler(nn.Module):
    """Reduce the two spatial axes of every CLIP patch raster independently."""

    def __init__(self, config: LlavaNextVideoConfig):
        """Use non-overlapping windows and retain the upstream pool parameter names."""
        super().__init__()
        vision = config.vision_config
        self.side = vision.image_size // vision.patch_size
        stride = config.spatial_pool_stride
        if config.spatial_pool_mode == "conv":
            self.pool = SpatialPatchProjection(vision.hidden_size, config.spatial_pool_out_channels, stride)
        elif config.spatial_pool_mode == "max":
            self.pool = nn.MaxPool2d(stride, stride)
        else:
            self.pool = nn.AvgPool2d(stride, stride)

    def forward(self, patches: Tensor) -> Tensor:
        """Return [frames, pooled patches, channels] in row-major spatial order."""
        grid = patches.unflatten(1, (self.side, self.side)).permute(0, 3, 1, 2)
        return self.pool(grid).flatten(2).transpose(1, 2).contiguous()


def frame_counts(counts) -> tuple[int, ...] | None:
    """Validate optional positive frame counts in clip occurrence order."""
    if counts is None:
        return None
    if isinstance(counts, Tensor):
        if counts.ndim != 1 or counts.dtype not in (torch.int32, torch.long):
            raise ValueError("Expected an integer video_frame_counts vector")
        counts = counts.tolist()
    if (not isinstance(counts, (tuple, list)) or not counts
            or any(type(n) is not int or n < 1 for n in counts)):
        raise ValueError("Provide one positive frame count per video")
    return tuple(counts)


def video_groups(pixels: Tensor, video_frame_counts=None) -> tuple[Tensor, ...]:
    """Split flat or padded normalized pixels into views of the real frames.

    Flat pixels describe one video unless explicit counts partition the batch.
    Padded clips retain only their leading real frames. Pixel values never
    determine whether a particular frame is padding.
    """
    counts = frame_counts(video_frame_counts)
    if not isinstance(pixels, Tensor) or pixels.ndim not in (4, 5) or not pixels.numel():
        raise ValueError("Expected nonempty video pixels [clips, frames, channels, side, side] or flat frames")
    if pixels.ndim == 4:
        if counts is None:
            return (pixels,)
        if sum(counts) != len(pixels):
            raise ValueError("Packed video frames disagree with video_frame_counts")
        return pixels.split(counts)
    if counts is None:
        return pixels.unbind()
    if len(counts) != len(pixels) or max(counts) > pixels.size(1):
        raise ValueError("Expected enough frames for each video in video_frame_counts")
    return tuple(clip[:n] for clip, n in zip(pixels, counts, strict=True))


def projected_video(features, config, video_frame_counts, device):
    """Normalize cached frames or per-clip blocks to a flat text-width matrix.

    A two-dimensional tensor contains packed video tokens. A three-dimensional
    tensor retains one row per frame and a sequence preserves clip boundaries.
    Explicit counts may recover those boundaries after cache deduplication.
    """
    counts = frame_counts(video_frame_counts)
    width, patches = config.text_config.hidden_size, config.video_tokens_per_frame

    def matrix(block):
        """Keep complete projected frame grids on the embedding device."""
        if (not isinstance(block, Tensor) or not block.is_floating_point() or block.device != device
                or not block.numel() or block.ndim not in (2, 3) or block.size(-1) != width
                or (block.ndim == 3 and block.size(1) != patches)
                or (block.ndim == 2 and len(block) % patches)):
            raise ValueError("Expected complete floating-point projected video frames on the model device")
        return block.reshape(-1, width)

    if isinstance(features, (list, tuple)):
        if not features:
            raise ValueError("Expected at least one projected video")
        blocks = [matrix(block) for block in features]
        lengths = tuple(len(block) // patches for block in blocks)
        if counts is not None and counts != lengths:
            raise ValueError("Projected clips disagree with video_frame_counts")
        return torch.cat(blocks), lengths
    packed = matrix(features)
    if counts is not None and len(packed) != sum(counts) * patches:
        raise ValueError("Projected video length disagrees with video_frame_counts")
    return packed, counts


def validate_video_spans(ids, valid, config, counts, total_frames):
    """Require a visible contiguous span per clip, or per frame for flat replay."""
    marker = ids == config.video_token_id
    if (marker & ~valid).any():
        raise ValueError("Video markers cannot occupy masked slots")
    patches = config.video_tokens_per_frame
    slots = marker.flatten().nonzero(as_tuple=True)[0]
    if slots.numel() != total_frames * patches:
        raise ValueError("Video marker count disagrees with the supplied frames")
    if total_frames:
        if counts is None:
            spans = slots.view(total_frames, patches)
            start, end, length = spans[:, 0], spans[:, -1], patches
        else:
            length = slots.new_tensor(counts) * patches
            stop = length.cumsum(0)
            start, end = slots[stop - length], slots[stop - 1]
        if ((end - start + 1 != length) | (start // ids.size(1) != end // ids.size(1))).any():
            raise ValueError("Each video requires a contiguous marker span within one row")
    return marker
