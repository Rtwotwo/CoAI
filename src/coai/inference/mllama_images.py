"""Immutable CPU tile snapshots for the Llama 3.2 Vision inference path.

Stable media identities can avoid repeated preprocessing and hashing.
https://docs.vllm.ai/en/stable/features/multimodal_inputs/
https://docs.vllm.ai/en/stable/design/mm_processing/

Here only the issuing cache can bind a handle to a content fingerprint.
Snapshot pixels remain private, so callers cannot change an image while
retaining an old identity. The owning MllamaImageCache holds its lock
across registration, lookup, use and release.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ..generation.prefix.features import ProjectedInput
from ..generation.prefix.profiling import measured
from ..models.vision_language.mllama import MllamaVisionConfig, choose_grid, tile_image
from .prepared import PreparedImage, PreparedImageInfo


@dataclass(frozen=True)
class _Entry:
    namespace: str
    image: ProjectedInput
    size: int


@measured("image_tiles")
def _process(image, device, config):
    """Time the native resize and tiling separately from content hashing."""
    return tile_image(image.to(device), config)


class TileSnapshots:
    """Explicitly retained tiles, independent of the projected KV LRU.

    The registration unit is a complete image. The CPU budget includes
    active tiles in their original floating dtype. Model weights, image
    projections, metadata and temporary interpolation buffers are separate.
    """

    def __init__(self, maximum: int, per_namespace: int | None):
        if type(maximum) is not int or maximum < 0:
            raise ValueError("max_prepared_image_bytes must be a nonnegative integer")
        if per_namespace is None:
            per_namespace = maximum
        elif type(per_namespace) is not int or not 0 < per_namespace <= maximum:
            raise ValueError("max_namespace_prepared_image_bytes must fit the enabled image budget")
        self.maximum = maximum
        self.per_namespace = per_namespace
        self.entries: dict[PreparedImage, _Entry] = {}
        self.charges: dict[str, int] = {}
        self.total = self.prepared = self.released = self.uses = 0

    def info(self) -> PreparedImageInfo:
        return PreparedImageInfo(len(self.entries), self.total, self.maximum, self.prepared, self.uses, self.released)

    def _size(self, image: Tensor, config: MllamaVisionConfig) -> int:
        """Check cheap shape and byte constraints before allocating a canvas."""
        if not isinstance(image, Tensor) or image.device.type != "cpu":
            raise TypeError("Registration requires a CPU image tensor")
        if (image.layout != torch.strided or image.ndim != 3 or image.size(0) != config.num_channels
                or not image.is_floating_point() or not image.numel()):
            raise ValueError("Expected a nonempty floating CHW image")
        h, w = choose_grid(image.size(1), image.size(2), config)
        return h * w * config.num_channels * config.image_size ** 2 * image.element_size()

    @measured("image_registration", host_only=True)
    def register(
        self, images: Sequence[Tensor], config: MllamaVisionConfig, namespace: str,
    ) -> tuple[PreparedImage, ...]:
        """Publish the entire registration batch or leave occupancy unchanged."""
        if not self.maximum:
            raise RuntimeError("Set max_prepared_image_bytes to enable image registration")
        if isinstance(images, Tensor) or not isinstance(images, Sequence) or not images:
            raise ValueError("Expected a nonempty sequence of CPU images")
        images = tuple(images)
        sizes = [self._size(image, config) for image in images]
        delta = sum(sizes)
        charge = self.charges.get(namespace, 0) + delta
        if charge > self.per_namespace or self.total + delta > self.maximum:
            raise BufferError("Prepared image tensor budget exceeded")

        pending = {}
        for image, size in zip(images, sizes, strict=True):
            tiles, ratio = _process(image, image.device, config)
            owned = tiles.detach().clone(memory_format=torch.contiguous_format)
            if owned.numel() * owned.element_size() != size:
                raise RuntimeError("Planned and actual tile payloads differ")
            item = ProjectedInput.image(owned, (ratio, len(owned)))
            pending[PreparedImage()] = _Entry(namespace, item, size)
        self.entries.update(pending)
        self.charges[namespace] = charge
        self.total += delta
        self.prepared += len(pending)
        return tuple(pending)

    def resolve(self, handle: PreparedImage, namespace: str) -> ProjectedInput:
        """Return a private read-only operand. Never issue this tensor to a caller."""
        entry = self.entries.get(handle) if type(handle) is PreparedImage else None
        if entry is None or entry.namespace != namespace:
            raise ValueError("Unknown prepared image for this cache and namespace")
        return entry.image

    def release(self, handle: PreparedImage, namespace: str) -> bool:
        if type(handle) is not PreparedImage:
            raise TypeError("Expected a PreparedImage handle")
        entry = self.entries.get(handle)
        if entry is None or entry.namespace != namespace:
            return False
        del self.entries[handle]
        self.charges[namespace] -= entry.size
        if not self.charges[namespace]:
            del self.charges[namespace]
        self.total -= entry.size
        self.released += 1
        return True

    def clear(self, namespace: str | None) -> None:
        for handle, entry in list(self.entries.items()):
            if namespace is None or entry.namespace == namespace:
                self.release(handle, entry.namespace)

    @measured("image_operands")
    def operands(self, media, config: MllamaVisionConfig, namespace: str):
        """Resolve handles before doing work on any unregistered images.

        MllamaProcessor uses the first image's device and dtype for the
        canvas. A preprocessed CPU image cannot reproduce interpolation on
        a different device. Require CPU media for such mixed requests.
        After conversion to a different packed dtype, rehash the resulting
        bytes so raw and prepared inputs always address the same projection.
        """
        items = [part for row in media for part in row]
        handles = [part for part in items if isinstance(part, PreparedImage)]
        prepared = {part: self.resolve(part, namespace) for part in handles}
        if handles and any(isinstance(x, Tensor) and x.device.type != "cpu" for x in items):
            raise ValueError("Mix prepared images with CPU image tensors only")
        first = items[0]
        if isinstance(first, PreparedImage):
            first = prepared[first].pixels
        images, counts = [], []
        for row in media:
            sizes = []
            for item in row:
                if isinstance(item, PreparedImage):
                    image = prepared[item]
                    if image.pixels.dtype != first.dtype:
                        image = ProjectedInput.image(image.pixels.to(first.dtype), image.grid)
                else:
                    tiles, ratio = _process(item, first.device, config)
                    image = ProjectedInput.image(tiles.to(first.dtype), (ratio, len(tiles)))
                images.append(image)
                sizes.append(image.grid[1])
            counts.append(sizes)
        return images, counts, len(handles)
