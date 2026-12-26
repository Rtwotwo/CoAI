"""One AnyRes layout shared by preprocessing, fusion and prefix planning.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/image_processing_utils.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/mm_utils.py
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .configuration_llava_next import LlavaNextConfig


@dataclass(frozen=True)
class ImageLayout:
    """Pixel canvas, detail tile grid and symmetric crop in patch coordinates."""

    size: tuple[int, int]
    canvas: tuple[int, int]
    rows: int
    columns: int
    patches: int
    top: int
    left: int

    @property
    def tiles(self):
        return 1 + self.rows * self.columns

    @property
    def tokens(self):
        height = self.rows * self.patches - 2 * self.top
        width = self.columns * self.patches - 2 * self.left
        return self.patches ** 2 + height * (width + 1)

    @property
    def resized(self):
        """Fit the original image inside the canvas before centering it."""
        h, w = self.size
        ch, cw = self.canvas
        if cw / w < ch / h:
            return min(ch, math.ceil(h * (cw / w))), cw
        return ch, min(cw, math.ceil(w * (ch / h)))


def image_layout(config: LlavaNextConfig, height: int, width: int) -> ImageLayout:
    """Maximize usable source pixels, then minimize waste, preserving tie order."""
    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
        raise ValueError("Expected a positive original image height and width")

    def score(canvas):
        h, w = canvas
        scale = min(h / height, w / width)
        used = min(int(height * scale) * int(width * scale), height * width)
        return used, used - h * w

    canvas = max(config.image_grid_pinpoints, key=score)
    side = config.vision_config.image_size
    rows, cols = canvas[0] // side, canvas[1] // side
    patches = side // config.vision_config.patch_size
    h, w = rows * patches, cols * patches
    # Feature unpadding uses symmetric floor margins. An odd leftover patch
    # survives, even though the pixel canvas put the extra pixel at the end.
    top = left = 0
    if width / height > w / h:
        top = (h - int(round(height * (w / width), 7))) // 2
    else:
        left = (w - int(round(width * (h / height), 7))) // 2
    return ImageLayout((height, width), canvas, rows, cols, patches, top, left)


def batch_layouts(config, image_sizes):
    if (not isinstance(image_sizes, Tensor) or image_sizes.ndim != 2 or image_sizes.size(1) != 2
            or image_sizes.dtype not in (torch.int32, torch.long) or not len(image_sizes)):
        raise ValueError("Expected integer image_sizes [images, 2] in height, width order")
    return tuple(image_layout(config, h, w) for h, w in image_sizes.tolist())


def validate_spans(ids, valid, marker, layouts):
    """Check each image independently, including adjacent images of different lengths."""
    mask = ids == marker
    if (mask & ~valid).any():
        raise ValueError("Image markers cannot occupy masked slots")
    locations = mask.flatten().nonzero(as_tuple=True)[0]
    lengths = [layout.tokens for layout in layouts]
    if locations.numel() != sum(lengths):
        raise ValueError("Image marker count disagrees with the AnyRes geometry")
    if lengths:
        sizes = locations.new_tensor(lengths)
        end = sizes.cumsum(0)
        first, last = locations[end - sizes], locations[end - 1]
        if ((last - first + 1 != sizes) | (first // ids.size(1) != last // ids.size(1))).any():
            raise ValueError("Each image needs one contiguous marker span within a single row")
    return mask
