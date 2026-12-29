# Idefics3 prefix reuse

Run the [CPU example](../examples/idefics3_prefix.py) with `src` on the Python path.
It uses small random weights and a padded image. The two-token header and four
image markers form a six-token prefix shared by two questions.

| Request in order | KV tokens reused | Projection hits | Views encoded |
| --- | ---: | ---: | ---: |
| Cold prompt | 0 | 0 | 1 |
| Change the question after the image | 6 | 0 | 0 |
| Change the header before the image | 0 | 1 | 0 |
| Repeat the last prompt | 7 | 0 | 0 |

## Serving a processed prompt

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Idefics3Processor
from coai.generation import MultimodalPrefixCache

config = AutoConfig.for_model("idefics3")
model = AutoModelForImageTextToText.from_config(config).eval()
prompt = Idefics3Processor(config)([[[1, 3], torch.ones(3, 12, 16), [4]]])
next_text_ids = torch.tensor([[5, 6]])
store = MultimodalPrefixCache(
    model, block_size=16, max_bytes=64 << 20, max_feature_bytes=8 << 20,
)
result = store.prefill(prompt, namespace="session-42")
logits, cache = model.decode(next_text_ids, result.cache)
```

Keep the store across requests to the same model. Use a distinct namespace
for each isolation boundary. The [harness](../src/coai/harness/vlm/multimodal.py)
also accepts `prepare(prompt, prefix_cache=store, namespace="session-42")`.
Its `reuse` field reports the same counters as `result.usage`.

* The tree matches complete blocks of up to `block_size` text tokens and whole
  image views. Adjacent views have separate boundaries. A changed header
  invalidates the subsequent contextual KV for that request.
* The separate projection cache keys each view by its processed pixel tensor
  and optional binary pixel mask. It reuses the connector output across different
  headers. Repeated missing views in one row are encoded once and gathered back
  in prompt order. `coalesced_images` counts those extra occurrences.
* A KV hit skips projection lookup for the matched images. With
  `max_feature_bytes=0` (the default), unmatched views go through the tower
  with their original masks. The two budgets cover retained tensor payloads.
  Returned snapshots remain usable after eviction.
* The store clears both caches when it detects model revisions such as in-place
  weight updates. Use `store.clear(namespace="session-42")` to end one session
  and `store.clear()` after untracked changes such as replacing a forward hook.

## Inputs and continuation

Use an unlabelled [Idefics3 processor](idefics3.md) prompt. Text-only and
image rows can share a batch. Matching ignores masked text padding and restores
the original key mask and per-row positions for decoding. Each nonzero image
slot needs a contiguous run of markers in the visible token sequence. The run
length is `(side // patch_size // scale_factor) ** 2` for the supplied square.
An all-zero slot is padding. Each crop and global view is a separate image.

Use direct `model.prefill` for explicit `position_ids` or external
`image_hidden_states`. Ordinary `model.decode` accepts text only.
To append an image, submit the complete updated prompt to the store.

The [CPU tests](../tests/harness/test_idefics3_prefix.py) compare logits, visible
KV entries, cursors and text continuation with fresh prefill. The implementation
follows the [Idefics3 image layout](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py)
and [content-aware prefix keys](https://docs.vllm.ai/en/latest/design/prefix_caching/).
