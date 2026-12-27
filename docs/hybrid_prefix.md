# Hybrid multimodal prefix reuse

[Compare four checkpoint layouts under eviction](hybrid_pressure.md)
and check that private video branches survive the loss of shared history.
[Bound recurrent replay](bounded_replay.md) across edits under an explicit
byte limit, including requests split across multiple physical batches.

The examples below use the default `hybrid_policy="all"`. See the
[hybrid checkpoint comparison](hybrid_cache.md) for request-end, media
and on-demand branch placement with independent prefill chunk limits.

Keep one `MultimodalPrefixCache` across requests to an evaluation-mode Qwen3.5 model. Assign a separate namespace to each isolation domain. The example uses the tiny default model and one normalized image.

```python
import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_5_vl import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor,
)

config = Qwen3_5Config()
model = Qwen3_5ForConditionalGeneration(config).eval()
processor = Qwen3_5Processor(config)
store = MultimodalPrefixCache(
    model, block_size=3, max_bytes=1 << 20, max_feature_bytes=1 << 16,
)
image = torch.randn(3, 16, 24)


def ask(last):
    prompt = processor([[[1, 2, 3], image, [4, 5, 6, last]]])
    return store.prefill(prompt, namespace="session-7")


first = ask(7)
assert ask(7).usage.computed_tokens == 0
branch = ask(8)
assert branch.usage.matched_images == (1,)
assert branch.usage.computed_tokens == 1
logits, cache = model.decode(torch.tensor([[9]]), branch.cache)
```

## What a hit restores

By default the planner removes padding, splits each text run into blocks of up to `block_size` tokens and keeps each image or complete video together. Matching stops at the first changed block. A short final text block matches only as a whole. Changing a later video frame or an internal timestamp invalidates the entire video block.

For incremental clips, [temporal group matching](qwen3_media_cache.md#reuse-complete-temporal-groups)
retains complete wrapped groups before the first change. Every timestamp
still participates in the decoder path. A group is also the smallest
video input a bounded prefill call can process.

Models with `hybrid_prefix = True` run the decoder once per missing block. Each boundary saves the last hidden vector, the next rotary coordinate, the new attention keys and values, and a complete copy of each recurrent matrix and convolution history. A later recurrent state cannot reconstruct an earlier one. A hit joins attention columns along the matched path and takes recurrent state from its last node. An exact hit runs only the language head after lookup and restoration of the matching state.

Returned snapshots are independent. For padded batches, the store scatters attention columns to visible slots, restores the key mask and stacks recurrent tensors by row. Padding leaves the recurrent state and rotary cursor unchanged. Use `cache.select(indices)` to duplicate or reorder rows before decoding.

## Sizing and invalidation

- `max_bytes` bounds retained decoder tensors. Each edge costs its new K/V columns plus the full recurrent tensors and one hidden vector at their actual dtypes. Short blocks increase the number of fixed-size copies and decoder calls. Python metadata, temporary allocations and returned snapshots are outside this budget.
- The store evicts least-recently-used leaves while protecting the current path. If the next edge and its ancestors exceed the budget, prefill still finishes. Only the contiguous prefix that fits can be reused.
- `max_feature_bytes` separately bounds projected images and videos. A changed question or timestamp can reuse unchanged pixels and grids within a namespace. An exact decoder hit skips projection lookup. Inspect both budgets with `store.info()` and `store.feature_info()`.
- Model revision changes invalidate both stores. Use `store.clear(namespace="session-7")` to forget one namespace, or `store.clear()` after changing untracked behavior such as hooks or external adapters.
