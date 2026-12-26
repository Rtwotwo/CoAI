# Qwen3-VL image and video reuse

Set `max_feature_bytes` on `MultimodalPrefixCache` to retain vision outputs across
questions. The default of zero keeps only the KV tree. Use an evaluation model,
a separate namespace for each isolation boundary and ordinary processor inputs.

```python
import torch

from coai import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.qwen3_vl import Video

config = Qwen3VLConfig()
model = Qwen3VLForConditionalGeneration(config).eval()
process = Qwen3VLProcessor(config)
cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 20)

image = torch.randn(3, 16, 24)
frames = torch.randn(3, 3, 16, 16)
first = process([[[1], image, Video(frames, [[5], [6]]), [9]]])
second = process([[[2], image, Video(frames, [[5], [7, 8]]), [9]]])

cache.prefill(first, namespace="session")
result = cache.prefill(second, namespace="session")
assert result.usage.matched_tokens == (0,)
assert result.usage.projected_hits == 2
logits, state = model.decode(torch.tensor([[10]]), result.cache)
```

## What changes on a hit

- An exact KV match skips projection lookup. Changing only the final question
  can also reuse the preceding media KV blocks without any projection hits.
- A different header invalidates downstream KV. Identical preprocessed patches,
  dtype, modality and temporal and spatial grid can still reuse each tower output.
  Images and single-group videos have separate keys even with identical patches.
- A video is one item, including every temporal group. Changing a timestamp
  preserves its projection. The decoder processes the new label tokens and
  recomputes positions from the last matching cursor. Changing even the final
  frame invalidates the whole video projection.
- Padding is stripped for matching and restored in the issued KV snapshot.
  Supply complete media in their original row order on every request. The
  planner validates spans and grids even for warm requests.

## Sizing and measurement

For a grid `(t, h, w)` in patches, the merged token count is
`t * h * w / spatial_merge_size**2`. Each token retains the final embedding
and one residual per DeepStack level. Multiply the token count by
`(1 + number_of_levels) * hidden_size * bytes_per_element` for the retained
payload. The default FP32 model uses 768 bytes per merged token. An item larger
than the budget is computed for that request and bypasses storage.

`cache.feature_info().images` counts resident images and whole videos.
`projected_hits` and `projected_misses` count items in unmatched suffixes.
`coalesced_images` counts duplicate misses within a row and modality, including
duplicate videos. One vision call can encode several unique misses. To measure
projection reuse, vary the first text block while keeping media fixed and check
both KV and feature counters. Use `cache.clear(namespace="session")` to release
both kinds of entries for the session. Tracked model changes invalidate both.

For a five-frame replay, run `coai-bench prefix --family qwen3_vl --frames 5 --profile`.
The [controlled timings](prefix_profile.md) distinguish a changed question
from a changed timestamp. Each clip occupies one projection entry, regardless
of the number of temporal patches. Changing a timestamp can reuse every
projected level but must rebuild the affected decoder context.

The [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631) describes
DeepStack and textual time alignment. The [reference implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
shows how intermediate visual features enter the decoder.
