"""Reuse independent Llama 3.2 Vision cross-attention projections by image.

Meta's encoder treats images as separate batch items, with attention across
tiles *within* an image. Cross keys and values are stationary in language time.
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py

The per-image index and request assembly are CoAI inference utilities.
For the distinction between media identity and prompt positions, see
https://docs.vllm.ai/en/stable/design/mm_processing/
"""

from collections.abc import Sequence
from threading import RLock

import torch
from torch import Tensor

from ..generation.prefix.features import FeatureCacheInfo, ProjectedInput, ProjectionStore
from ..generation.prefix.profiling import measured, phase
from ..generation.prefix.store import model_revision
from ..models.vlm.mllama import (
    MllamaForConditionalGeneration, MllamaProcessor, MllamaVisionMemory, image_routes,
)
from ..nn.attn.cross import TileIndex, plan_indexed_tiles, plan_shared_tiles
from .mllama_images import TileSnapshots
from .prepared import PreparedImage, PreparedImageInfo


def _validate_namespace(namespace: str) -> None:
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("A nonempty namespace is required for image reuse")


class MllamaImageCache:
    """A byte-bounded, tenant-scoped visual KV store for one evaluation model.

    Each resident entry owns one matrix containing all cross layers, both
    projections and all KV heads for the image's real tiles. Store neither
    the original pixels nor any text, attention masks or positional state.
    The caller supplies a trusted namespace on every lookup.

    max_bytes limits persistent KV only. max_namespace_bytes optionally
    limits each namespace within that total. max_encode_batch bounds the
    number of distinct images in each vision call, including when retention
    is disabled. The returned prompt owns fresh storage. Its
    storage and the temporary vision buffers are outside the LRU budget.

    With share_rows=True, rows from the same trusted batch can read a
    single compact projection layout. Treat this memory as read-only.
    A row can see only its own mapped slots through attention. Select
    rows to obtain independently writable snapshots. Unrelated images
    that would widen the attention grid use ordinary private storage.

    Set indexed_tile_block to a positive tile count for an indirect bank.
    The bank stores one projection per distinct image across the batch.
    Logical occurrences retain individual masks, including duplicate images.
    If share_rows is also enabled, the zero-stride path takes priority when
    it fits. The bank is used for other compact batches. Both layouts are
    read-only within a trusted request. Calling select produces private KV.

    Construct the model normally and call eval() before reuse. Do not
    modify weights concurrently with an in-flight request. Updates using
    ordinary versioned PyTorch operations invalidate the entire store.
    """

    def __init__(
        self,
        model: MllamaForConditionalGeneration,
        *,
        max_bytes: int,
        max_namespace_bytes: int | None = None,
        max_encode_batch: int = 8,
        share_rows: bool = False,
        indexed_tile_block: int | None = None,
        max_prepared_image_bytes: int = 0,
        max_namespace_prepared_image_bytes: int | None = None,
    ):
        if not isinstance(model, MllamaForConditionalGeneration):
            raise TypeError("Expected an Mllama conditional generation model")
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        if type(max_encode_batch) is not int or max_encode_batch < 1:
            raise ValueError("max_encode_batch must be a positive integer")
        self.model = model
        if type(share_rows) is not bool:
            raise ValueError("share_rows must be a boolean")
        if indexed_tile_block is not None:
            if type(indexed_tile_block) is not int or indexed_tile_block < 1:
                raise ValueError("indexed_tile_block must be a positive integer")
            if not model.config.compact_memory:
                raise ValueError("Indexed image KV requires compact_memory=True")
        self.indexed_tile_block = indexed_tile_block
        self.share_rows = share_rows
        self.max_encode_batch = max_encode_batch
        self._store = ProjectionStore(max_bytes, max_namespace_bytes, label="max_namespace_bytes")
        self._tiles = TileSnapshots(max_prepared_image_bytes, max_namespace_prepared_image_bytes)
        self._vision_config = model.config.vision_config
        self._lock = RLock()
        self._revision = None

    def _check_geometry(self):
        """Weight updates can reuse tiles. A changed tiling policy cannot."""
        config = self.model.config.vision_config
        if config != self._vision_config:
            self._tiles.clear(None)
            self._store.clear(None)
            self._vision_config = config

    def prepared_tile_counts(
        self, handles: Sequence[PreparedImage], *, namespace: str,
    ) -> dict[PreparedImage, int]:
        """Validate a planning batch without touching KV, pixel data or usage counts."""
        _validate_namespace(namespace)
        with self._lock:
            self._check_geometry()
            return {handle: self._tiles.resolve(handle, namespace).grid[1] for handle in handles}

    def _refresh(self) -> tuple:
        self._check_geometry()
        revision = model_revision(self.model.model)
        if revision != self._revision:
            self._store.clear(None)
            self._revision = revision
        return revision

    def info(self) -> FeatureCacheInfo:
        """Report live occupancy and cumulative hit, miss and eviction counts."""
        with self._lock:
            self._refresh()
            return self._store.info()

    def namespace_usage(self, namespace: str) -> tuple[int, int]:
        """Return the number of images and their total payload in bytes."""
        _validate_namespace(namespace)
        with self._lock:
            self._refresh()
            return self._store.namespace_usage(namespace)

    def prepared_image_info(self) -> PreparedImageInfo:
        """Report owned CPU payload and cumulative handle registration and use counts."""
        with self._lock:
            self._check_geometry()
            return self._tiles.info()

    def prepared_image_bytes(self, namespace: str) -> int:
        """Read one namespace's CPU occupancy, excluding projected device KV."""
        _validate_namespace(namespace)
        with self._lock:
            self._check_geometry()
            return self._tiles.charges.get(namespace, 0)

    @torch.no_grad()
    def prepare_images(self, images: Sequence[Tensor], *, namespace: str) -> tuple[PreparedImage, ...]:
        """Atomically register CPU CHW images and return local opaque handles.

        Use the same handles in any order in prepare() or prefill(). The
        registry holds a private tile copy until explicit release, clear()
        or a change in vision configuration. No model execution is required.
        """
        _validate_namespace(namespace)
        with self._lock:
            self._check_geometry()
            return self._tiles.register(images, self._vision_config, namespace)

    def prepare_image(self, image: Tensor, *, namespace: str) -> PreparedImage:
        """Register a single CPU image and compute its content key once."""
        return self.prepare_images([image], namespace=namespace)[0]

    def release_image(self, handle: PreparedImage, *, namespace: str) -> bool:
        """Revoke one handle, leaving independently cached projections available."""
        _validate_namespace(namespace)
        with self._lock:
            return self._tiles.release(handle, namespace)

    def clear_projections(self, namespace: str | None = None) -> None:
        """Drop visual KV while keeping reusable CPU images and issued prompts."""
        if namespace is not None:
            _validate_namespace(namespace)
        with self._lock:
            self._store.clear(namespace)

    def clear(self, namespace: str | None = None) -> None:
        """Revoke handles and drop projections without changing issued prompts."""
        with self._lock:
            self.clear_projections(namespace)
            self._tiles.clear(namespace)

    def _encode(self, images: list[ProjectedInput]) -> list[Tensor]:
        """Encode unique misses on full canvases and retain only active columns.

        The reference vision stack sees padded tiles during encoding. Dropping
        those slots before the last vision layer changes the result. After
        projection, no language token can attend to an inactive column.
        """
        device = self.model.embedding.weight.device
        config = self.model.config
        vision = config.vision_config
        outputs = []
        for start in range(0, len(images), self.max_encode_batch):
            group = images[start:start + self.max_encode_batch]
            pixels = group[0].pixels.new_zeros(
                len(group), 1, vision.max_num_tiles, *group[0].pixels.shape[1:],
            )
            for row, image in enumerate(group):
                pixels[row, 0, :image.grid[1]].copy_(image.pixels)
            layout = torch.tensor([item.grid for item in group], device=device)
            columns = torch.arange(vision.max_num_tiles, device=device)
            active = columns[None, None] < layout[:, 1, None, None]
            memory = self.model.prepare_images(
                pixels.to(device), layout[:, :1].contiguous(), active, compact=True,
            )
            if memory.revision != self._revision:
                raise RuntimeError("Model changed during vision encoding")
            for row, image in enumerate(group):
                length = image.grid[1] * vision.patches_per_tile
                # [layer * pair * head, patches * head_dim]. The packed matrix
                # never references a different image in the encoder batch.
                parts = [
                    memory.layers[layer][name][row, :, :length]
                    for layer in config.text_config.cross_attention_layers
                    for name in ("key", "value")
                ]
                if any(part.dtype != parts[0].dtype for part in parts):
                    raise ValueError("Image reuse requires uniform key and value precision")
                outputs.append(torch.cat(parts, dim=0).flatten(1))
            del parts, memory, pixels
        return outputs

    @measured("image_kv_assembly")
    def _assemble(self, matrices, counts, revision, images) -> MllamaVisionMemory:
        """Scatter projected images into request-local compact or full slots.

        Width is a property of this request alone. An occurrence may move
        to another row, appear twice, or follow a different number of tiles
        than it did on the miss. Empty rows have no active physical slots.
        """
        config = self.model.config
        text, vision = config.text_config, config.vision_config
        compact = config.compact_memory
        tile_limit = vision.max_num_tiles
        patches = vision.patches_per_tile
        batch = len(counts)
        image_width = max(map(len, counts))
        width = max(map(sum, counts)) if compact else image_width * tile_limit
        cross = text.cross_attention_layers
        plan = None
        if self.share_rows and compact and batch > 1:
            plan = plan_shared_tiles([item.identity for item in images], counts, tile_limit)
        tile_index = None
        bank_tiles = width
        if plan is None and self.indexed_tile_block is not None:
            plan = plan_indexed_tiles([item.identity for item in images], counts, tile_limit)
            bank_tiles = plan.tiles
            tile_index = TileIndex(
                plan.addresses, tiles=bank_tiles, block_size=self.indexed_tile_block, device=matrices[0].device,
            )
        rows = [sizes + [0] * (image_width - len(sizes)) for sizes in counts]
        data = matrices[0].new_zeros(
            len(cross), 2, 1 if plan else batch, text.num_key_value_heads, bank_tiles * patches, text.head_dim,
        )
        if plan is not None:
            # Copy from the LRU once per planned source. Even if it is
            # cleared immediately, this request owns all required storage.
            for index, offset, tiles in plan.sources:
                target = data[:, :, 0, :, offset * patches:(offset + tiles) * patches]
                target.copy_(matrices[index].view(target.shape))
            slots = plan.slots
            if tile_index is None:
                data = data.expand(-1, -1, batch, -1, -1, -1)
        else:
            slots = []
            occurrence = 0
            for row, sizes in enumerate(counts):
                physical = []
                for col, tiles in enumerate(sizes):
                    base = col * tile_limit
                    start = (len(physical) if compact else base) * patches
                    physical.extend(range(base, base + tiles))
                    target = data[:, :, row, :, start:start + tiles * patches]
                    target.copy_(matrices[occurrence].view(target.shape))
                    occurrence += 1
                slots.append(physical + [-1] * (width - len(physical)) if compact else list(range(width)))
        device = data.device
        valid = torch.arange(tile_limit, device=device) < torch.tensor(rows, device=device)[:, :, None]
        layers = [{} for _ in range(text.num_hidden_layers)]
        for i, layer in enumerate(cross):
            layers[layer] = {"key": data[i, 0], "value": data[i, 1]}
        return MllamaVisionMemory(
            self.model.model.language_model.owner, tuple(layers), valid,
            torch.tensor(slots, device=device), patches, revision, tile_index,
        )

    @torch.no_grad()
    def prepare(self, rows: Sequence, *, namespace: str, include_cross_attention_mask: bool = True) -> dict:
        """Build a prompt suitable for model.prefill or MultimodalHarness.prepare.

        Supply interleaved ordinary token lists and normalized CHW tensors,
        as for MllamaProcessor. Preprocessing uses the device and dtype of
        the first image for the packed tiles. CPU inputs transfer only miss
        canvases to the model device. CUDA input hashing reads tiles on CPU.
        PreparedImage handles may be combined with other handles and CPU
        tensors. Registering images is optional and disabled by default.

        Leave include_cross_attention_mask enabled to inspect or restrict
        the grid. Disable it for the model's direct stored-tile routing.
        """
        _validate_namespace(namespace)
        with self._lock:
            if any(layer.training for layer in self.model.modules()):
                raise ValueError("Image reuse requires eval mode")
            revision = self._refresh()
            config = self.model.config
            processor = MllamaProcessor(config)
            tokens, media = processor.split_rows(rows, image_types=(Tensor, PreparedImage))
            prompt = processor._pack(tokens, None, self.model.embedding.weight.device)
            if not any(media):
                return prompt

            images, counts, uses = self._tiles.operands(media, config.vision_config, namespace)

            # Resolve under one lock. The store waits for producer events
            # and records readers before an entry can be evicted on CUDA.
            with phase("image_lookup"):
                matrices = self._store._resolve(namespace, images, self._encode)
            memory = self._assemble(matrices, counts, revision, images)
            prompt["memory"] = memory
            if include_cross_attention_mask:
                prompt["cross_attention_mask"] = image_routes(
                    prompt["input_ids"], prompt["attention_mask"], memory.tile_mask, config.image_token_id,
                )
            self._tiles.uses += uses
            return prompt

    @torch.no_grad()
    def prefill(self, rows: Sequence, *, namespace: str, compact_decode: bool = False):
        """Reuse projections, optionally retaining only the final route for text.

        The LRU remains available for new questions. The returned cache owns
        its visual tensors independently of future evictions or clear calls.
        """
        if type(compact_decode) is not bool:
            raise ValueError("compact_decode must be a boolean")
        return self.model.prefill(
            **self.prepare(rows, namespace=namespace, include_cross_attention_mask=False),
            compact_decode=compact_decode,
        )
