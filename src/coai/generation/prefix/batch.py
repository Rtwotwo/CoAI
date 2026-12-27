"""Issue dense multimodal prefix batches under a single store lock.

References
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://arxiv.org/abs/2312.07104
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py

Cold requests share one padded forward. Hot requests read trie segments
directly into disjoint ranges of the final snapshot. A mixed batch can
evict an earlier row while processing a later one, so a lookup never
outlives the corresponding copy. This policy is specific to CoAI.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from ...cache_utils import DecoderCache
from ..multimodal import MultimodalCache
from .profiling import phase
from .store import PrefixResult, PrefixUsage, _layer_views, _planes


class _Insertion(NamedTuple):
    """Views into a collective forward, valid only until insertion completes."""

    past_key_values: MultimodalCache
    last_hidden_state: Tensor
    position_ids: Tensor


def visible_row(snapshot: MultimodalCache, index: int, length: int) -> MultimodalCache:
    """Borrow an unpadded row, retaining the original multimodal cursor.

    The caller has already validated a right-padded full-history batch.
    Cropping the physical timeline before continuation matters for chunk
    masks and NoPE temperature, even with a correct rotary cursor.
    """
    kv = snapshot.kv
    row = slice(index, index + 1)
    layers = tuple({name: plane[row, :, :length] for name, plane in layer.items()}
                   for layer in kv.layers)
    return MultimodalCache(DecoderCache(kv.owner, length, 1, layers), snapshot.key_mask[row, :length],
                           snapshot.next_position[row])


def _cold(store, rows, lengths, prompt, namespace, strategy):
    """Insert only previously unowned edges, including forks within this batch."""
    with phase("decoder"):
        if store.model.config.model_type == "llama4":
            # The single-suffix adapter removes mask holes for one row.
            # Here we keep physical columns until each row is published.
            output = store.model.forward_features(**prompt, use_cache=True)
        else:
            # A dense cold batch bypasses the per-row projection adapter.
            # Preserve its limit without mutating the caller's prompt.
            if store._max_tiles_per_call is not None and prompt.get("pixel_values") is not None:
                prompt = dict(prompt, max_tiles_per_call=store._max_tiles_per_call)
            output = store.model.prefill_suffix(prompt, None)
    cache = output.past_key_values
    if type(cache) is not MultimodalCache or _planes(cache.kv) is None:
        raise ValueError("Expected homogeneous full-history key and value tensors")
    hidden = output.last_hidden_state
    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        # A previous insertion may have populated a common prefix or
        # evicted an earlier sibling. Resolve parents at commit time.
        path = store._lookup(row, namespace)
        if len(path) == len(row.blocks):
            continue
        parent = path[-1] if path else None
        start = parent.stop if parent else 0
        view = _Insertion(
            visible_row(cache, i, length), hidden[i:i + 1, start:length],
            output.position_ids[..., i:i + 1, start:length],
        )
        store._insert(row.blocks[len(path):], namespace, parent, view)
    with phase("head"):
        last = torch.tensor(lengths, device=hidden.device) - 1
        logits = store.model.lm_head(hidden[torch.arange(len(rows), device=hidden.device), last])
    # Intra-batch sharing here saves storage, not forward computation.
    store._misses += len(rows)
    zeros = (0,) * len(rows)
    return PrefixResult(logits, cache, PrefixUsage(lengths, zeros, zeros, zeros), strategy)


def _copy_path(path, target):
    """Copy a matched branch in reverse span order without rebuilding each row."""
    end = len(path)
    while end:
        tail = path[end - 1]
        span = tail.span
        span.acquire()
        count = tail.stop - span.start
        target[:, :, :, span.start:tail.stop].copy_(span.planes[:, :, :, :count])
        end -= tail.ordinal + 1


def _resident(store, rows, lengths, valid, namespace, *, strategy="mixed_batch"):
    """Restore hot spans in place and write recomputed rows into the same batch."""
    batch, width = valid.shape
    packed = vectors = None
    cursors, matched, images, videos = [], [], [], []
    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        path = store._lookup(row, namespace)
        count = len(path)
        if count == len(row.blocks):
            tail = path[-1]
            planes = tail.span.planes
            if packed is None:
                packed = planes.new_zeros(planes.size(0), batch, planes.size(2), width, planes.size(4))
                owner = tail.owner
            with phase("materialize"):
                _copy_path(path, packed[:, i:i + 1])
            # The span acquire above protects the boundary state as well.
            vector = tail.hidden
            cursors.append(tail.cursor)
            store._hits += 1
        else:
            # Materialize only this live row. Its parent may have been
            # evicted by a preceding request in this very batch.
            vector, snapshot, count = store._request(row, namespace, path=path)
            planes = _planes(snapshot.kv)
            if planes is None:
                raise ValueError("Expected dense key and value planes")
            if packed is None:
                first = planes[0]
                packed = first.new_zeros(len(planes), batch, first.size(1), width, first.size(3))
                owner = snapshot.kv.owner
            torch.stack(planes, out=packed[:, i:i + 1, :, :length])
            cursors.append(int(snapshot.next_position[0]))
            del snapshot
        if vectors is None:
            vectors = vector.new_empty(batch, vector.size(-1))
        vectors[i].copy_(vector)
        matched.append(row.blocks[count - 1].stop if count else 0)
        images.append(sum(b.media_count for b in row.blocks[:count] if b.kind == "image"))
        videos.append(sum(b.media_count for b in row.blocks[:count] if b.kind == "video"))
        del vector, planes, path
    with phase("head"):
        logits = store.model.lm_head(vectors)
    kv = DecoderCache(owner, width, batch, _layer_views(packed))
    snapshot = MultimodalCache(kv, valid.clone(), torch.tensor(cursors, device=valid.device))
    usage = PrefixUsage(lengths, tuple(matched), tuple(images), tuple(videos))
    return PrefixResult(logits, snapshot, usage, "resident_batch" if not usage.computed_tokens else strategy)


DENSE_FAMILIES = (
    "llama4", "llava", "llava_next", "internvl", "smolvlm", "idefics3",
    "qwen2_5_vl", "qwen3_vl", "mistral3", "ministral3_vl",
)


def needs_row_forward(model) -> bool:
    """Keep BF16 Llama 4 CUDA keys within the singleton numerical contract.

    The four-row, mixed-tile fixture in test_dense_batch_precision exposes
    a layer-two key deviation above the model's BF16 regression tolerance.
    Restrict only this combination. Do not change process precision flags,
    the checkpoint dtype or the packed read path for full hits.
    """
    weight = model.embedding.weight
    return model.config.model_type == "llama4" and weight.is_cuda and weight.dtype == torch.bfloat16


def dense_prefill(store, rows, valid, prompt, namespace, max_forward_tokens):
    """Execute a validated plan while holding the prefix store's lock.

    This path deliberately excludes independently trimmed local layers,
    recurrent state and feature LRUs. Never bypass their accounting.
    """
    if (store.model.config.model_type not in DENSE_FAMILIES or not store._coalesce
            or store._tiles is not None or store._features.info().max_bytes or store._video_groups):
        raise ValueError("Dense batching requires a supported full-history model with coalesced KV only")
    if valid.size(1) > store.model.config.text_config.max_position_embeddings:
        raise ValueError("Prompt exceeds the configured context for dense batching")
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Dense prefill requires right padding without internal holes")
    lengths = tuple(row.ids.numel() for row in rows)
    if max_forward_tokens is not None:
        if max(lengths) > max_forward_tokens:
            raise ValueError("A single prompt exceeds max_forward_tokens")
        if valid.numel() > max_forward_tokens:
            return _resident(store, rows, lengths, valid, namespace, strategy="bounded_batch")
    if len(rows) > 1 and needs_row_forward(store.model):
        return _resident(store, rows, lengths, valid, namespace, strategy="precision_batch")
    strategy = "cold_batch"
    for row in rows:
        first = row.blocks[0]
        root = store._nodes.get((namespace, None, first.identity))
        if root is None:
            continue
        # Llama 4 and InternVL can begin unrelated images with the same
        # opening marker. A single-tile Llama 4 prompt also includes an
        # overview separator. Recompute at most two leading tokens only
        # when no row in the batch matches its first image.
        if (len(rows) > 1 and first.kind == "text" and first.stop <= 2
                and len(row.blocks) > 1 and row.blocks[1].kind == "image"
                and (namespace, root, row.blocks[1].identity) not in store._nodes):
            strategy = "marker_replay"
            continue
        return _resident(store, rows, lengths, valid, namespace)
    return _cold(store, rows, lengths, prompt, namespace, strategy)
