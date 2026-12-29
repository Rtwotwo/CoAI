"""Schedule Mllama requests by their projected text and image KV payload.

The model geometry follows the Llama 3.2 Vision config and grouped caches
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mllama

The partitioning policy is a CoAI harness utility. It describes unquantized
prompt KV tensors only. It does not estimate peak allocator usage, temporary
vision features, candidate suffixes, metadata or model parameters.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...inference.mllama import MllamaImageCache
from ...inference.prepared import PreparedImage
from ...models.vlm.mllama import MllamaConfig, MllamaProcessor, choose_grid
from .multimodal import ChoiceScores, MultimodalHarness, _evaluate


@dataclass(frozen=True)
class MllamaBucket:
    """Rows in input coordinates, plus rectangular dimensions after packing."""

    rows: tuple[int, ...]
    text_width: int
    tiles_per_row: int
    text_kv_bytes: int
    image_kv_bytes: int

    @property
    def kv_bytes(self) -> int:
        return self.text_kv_bytes + self.image_kv_bytes


class MllamaBatcher:
    """Plan bounded prompt snapshots and stream candidate scoring in input order.

    The input format is the interleaved row format of MllamaProcessor. Each
    image consumes one language position, regardless of its patch count.
    Planning reads shapes only and does not stack images or allocate caches.
    max_kv_bytes limits the logical prompt payload of each individual bucket.
    Use the model's native precision without external autocast for exact sizes.
    """

    def __init__(
        self, model, *, max_batch_size: int = 8, max_kv_bytes: int | None = None,
        candidate_chunk_size: int = 4,
    ):
        if not isinstance(model.config, MllamaConfig) or not hasattr(model, "prefill"):
            raise TypeError("Expected an Mllama conditional generation model")
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("Expected a positive maximum batch size")
        if max_kv_bytes is not None and (type(max_kv_bytes) is not int or max_kv_bytes <= 0):
            raise ValueError("Expected a positive KV budget in bytes")
        self.harness = MultimodalHarness(model, chunk_size=candidate_chunk_size)
        self.processor = MllamaProcessor(model.config)
        self.max_batch_size = max_batch_size
        self.max_kv_bytes = max_kv_bytes

    def _dimensions(self, row, prepared):
        cfg = self.processor.config
        vision = cfg.vision_config
        tokens = tiles = 0
        for part in row:
            if isinstance(part, PreparedImage):
                tokens += 1
                tiles += prepared[part] if cfg.compact_memory else vision.max_num_tiles
            elif isinstance(part, Tensor):
                if (part.ndim != 3 or part.size(0) != vision.num_channels or not part.numel()
                        or not part.is_floating_point()):
                    raise ValueError("Expected a nonempty floating CHW image")
                tokens += 1
                if cfg.compact_memory:
                    h, w = choose_grid(part.size(1), part.size(2), vision)
                    tiles += h * w
                else:
                    tiles += vision.max_num_tiles
            elif isinstance(part, Sequence):
                tokens += len(self.processor._text(part))
            else:
                raise ValueError("Expected interleaved token sequences and images")
        if not tokens:
            raise ValueError("Each request needs at least one marker or text token")
        return tokens, tiles

    def plan(
        self, rows: Sequence, *, image_cache: MllamaImageCache | None = None, namespace: str | None = None,
    ) -> tuple[MllamaBucket, ...]:
        """Minimize call count, then padded KV, over contiguous sorted intervals.

        Sort by tile count and then text width, keeping ties stable. Each
        feasible interval contributes its padded byte count to the best
        partition of all earlier rows. The dynamic program scans at most
        max_batch_size predecessors for each endpoint. It is optimal for
        this fixed order. Every prepared handle is checked before the
        first bucket runs. Planning reads tile counts only and consumes
        neither a projection hit nor a registered image use.
        """
        if not rows:
            raise ValueError("Expected at least one request")
        if image_cache is None:
            if namespace is not None:
                raise ValueError("A namespace requires an image cache")
        elif not isinstance(image_cache, MllamaImageCache) or image_cache.model is not self.harness.model:
            raise ValueError("Image cache belongs to a different model")
        elif not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("Image caching requires a nonempty namespace")
        handles = [part for row in rows for part in row if isinstance(part, PreparedImage)]
        prepared = {}
        if handles:
            if image_cache is None:
                raise ValueError("Prepared handles require their issuing image cache and namespace")
            if any(isinstance(part, Tensor) and part.device.type != "cpu" for row in rows for part in row):
                raise ValueError("Mix prepared images with CPU image tensors only")
            prepared = image_cache.prepared_tile_counts(handles, namespace=namespace)
        cfg = self.processor.config
        text = cfg.text_config
        elem = self.harness.model.embedding.weight.element_size()
        pair = 2 * text.num_key_value_heads * text.head_dim * elem
        cross = len(text.cross_attention_layers)
        token_bytes = pair * (text.num_hidden_layers - cross)
        tile_bytes = pair * cross * cfg.vision_config.patches_per_tile
        sizes = [self._dimensions(row, prepared) for row in rows]
        order = sorted(range(len(rows)), key=lambda r: (sizes[r][1], sizes[r][0]))
        costs = [(0, 0)]
        links = []
        for end in range(1, len(order) + 1):
            best = None
            width = tiles = 0
            for start in range(end - 1, max(-1, end - self.max_batch_size - 1), -1):
                n, t = sizes[order[start]]
                width, tiles = max(width, n), max(tiles, t)
                text_cost = (end - start) * width * token_bytes
                image_cost = (end - start) * tiles * tile_bytes
                payload = text_cost + image_cost
                if self.max_kv_bytes is not None and payload > self.max_kv_bytes:
                    # Every earlier start increases or preserves both widths.
                    if start == end - 1:
                        raise ValueError(f"Request {order[start]} alone requires {payload} KV bytes")
                    break
                count, total = costs[start]
                candidate = count + 1, total + payload
                if best is None or candidate < best:
                    best = candidate
                    link = start, width, tiles, text_cost, image_cost
            costs.append(best)
            links.append(link)

        result = []
        end = len(order)
        while end:
            start, width, tiles, text_cost, image_cost = links[end - 1]
            result.append(MllamaBucket(tuple(order[start:end]), width, tiles, text_cost, image_cost))
            end = start
        return tuple(reversed(result))

    @torch.no_grad()
    def score(
        self, rows: Sequence, answers: Tensor, lengths: Tensor | None = None, *, shared: bool = True,
        image_cache: MllamaImageCache | None = None, namespace: str | None = None,
        compact_decode: bool = False,
    ) -> ChoiceScores:
        """Score each request once and scatter token scores into caller order.

        Prefix tensors are released before preparing the next group. Only
        scores and lengths span the full request collection. The attention
        mode and answer conventions match MultimodalHarness.score.

        Pass one trusted namespace for all rows when reusing visual KV.
        The persistent image budget is independent of the live bucket
        budget. Text KV and the last visible image group are always fresh.
        With compact_decode the planner still admits the full prompt. Only
        the state retained during answer scoring can shrink.
        """
        if type(compact_decode) is not bool:
            raise ValueError("compact_decode must be a boolean")
        groups = self.plan(rows, image_cache=image_cache, namespace=namespace)
        device = self.harness.model.embedding.weight.device
        _, _, sizes = self.harness._choices(answers, lengths, len(rows), device)
        scores = None
        for group in groups:
            selected = torch.tensor(group.rows, device=device, dtype=torch.long)
            batch = [rows[i] for i in group.rows]
            if image_cache is None:
                data = self.processor(batch, device=device)
            else:
                with _evaluate(self.harness.model):
                    data = image_cache.prepare(batch, namespace=namespace, include_cross_attention_mask=False)
            if compact_decode:
                data["compact_decode"] = True
            prefix = self.harness.prepare(data)
            del data
            actual = prefix.statistics.kv_bytes
            if (prefix.cache.kv.nbytes != group.text_kv_bytes or actual > group.kv_bytes
                    or (not compact_decode and actual != group.kv_bytes)):
                raise RuntimeError("Measured KV differs from the plan. Check precision and model configuration.")
            result = self.harness.score(
                prefix, answers.index_select(0, selected), sizes.index_select(0, selected), shared=shared,
            )
            if scores is None:
                scores = result.log_probs.new_empty(answers.shape)
            scores.index_copy_(0, selected, result.log_probs)
            del prefix, result
        return ChoiceScores(scores, sizes)
