# Keeping variable-length LLaVA prompts live

[Replay video sessions under memory pressure](prefix_pressure.md)
to compare LRU, FIFO, LFU and T-LRU with a fixed projection cache.

An image question, a clip and a short text prompt can have very different
lengths after the processor expands the media markers. Use
`coai.inference.LlavaBatcher` for a fixed set of requests that must all
remain ready to decode. It supports native [LLaVA](llava.md),
[LLaVA-NeXT](llava_next.md) and [LLaVA-NeXT-Video](llava_next_video.md)
with full-history KV and text-only continuation.

[Example](../examples/llava_batches.py) · [Planner](../src/coai/inference/ragged_plan.py) · [Runtime](../src/coai/inference/ragged.py) · [Benchmark](../src/coai/harness/vlm/llava_batches.py)

## Start with a small batch

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import LlavaBatcher

config = AutoConfig.for_model("llava_next_video", attention_backend="sdpa")
model = AutoModelForImageTextToText.from_config(config).eval()
engine = LlavaBatcher(model, max_batch_size=2, max_kv_bytes=128 * 1024)
rows = [
    [[1], torch.rand(3, 16, 32), [2]],
    [[3, 4]],
    [[5], torch.rand(5, 3, 16, 16), [6]],
]
batch = engine.prefill(rows, reserve_tokens=8)
scores, batch = engine.decode(batch, batch.greedy())
print(batch.plan.groups, batch.kv_bytes, scores.shape)
# Keep the video and fork the image question into two independent copies.
batch = engine.repack(batch, [2, 0, 0], policy="individual")
```

Inputs follow each native processor. Supply host token lists and CHW images,
plus TCHW clips for the video family. Construct the model outside inference
mode. Use eval mode, one device, one parameter dtype and a single CUDA stream
without autocast. The default configs use random weights. For an existing
CoAI checkpoint use `AutoModelForImageTextToText.from_pretrained(path)`.
Provide the token IDs and image normalization expected by that checkpoint.

## Choose a grouping policy

* `individual` runs one request per call and avoids prompt padding.
* `padded` runs one rectangular call if every row fits its width and budget.
* `bucket` sorts by expanded length and minimizes the number of groups,
  then the number of physical slots, subject to the row and byte limits.
  A loose budget and a high row limit can produce a single padded group.
  Set a smaller `max_batch_size` to limit per-call width in the batch dimension.

Inspect `engine.prepare(rows, reserve_tokens=8).plan` before running a model.
The host processor runs once per row. The planner includes every image and
video position. It rejects an infeasible burst before projection.
For each group multiply its longest prompt by its row count. Add up those
products, add one continuation reserve per request and multiply by
`engine.bytes_per_token`. The result is `plan.reserved_kv_bytes`.
The generic `plan_ragged` function accepts precomputed lengths as well.

The optional `MultimodalPrefixCache` must belong to the same model.
The runtime deducts its entire decoder reservation before planning a
batch. Pass a trusted isolation `namespace` on each prefix-enabled call.
Image and tile stores have separate limits. Use `prepare(..., project=True)`
and `prefill_prepared` for repeatable projected inputs without a prefix store.

The ordinary allowance covers **one live snapshot**. For the copy itself,
[plan the overlap](llava_repack.md) with `max_overlap_kv_bytes`. A fork
can increase total KV even after removing all holes. Release old snapshots
as soon as rollback is unnecessary. Budget separately for earlier branches,
temporary tensors, inputs, logits, model weights and allocator overhead.

## Continue, pause and branch

* `batch.logits` has shape `[requests, vocabulary]` in input order.
  `batch.greedy()` suppresses media tokens and returns `[requests, 1]`.
* Pass integer tokens and optional boolean `attention_mask` of shape
  `[requests, steps]` on the model device to `decode`. Ignore returned scores
  at hidden positions. A fully paused row keeps its previous next-token logits.
  Hidden slots still consume physical capacity until repacking.
* `repack` gathers visible keys and values in chronological order without
  rerunning the decoder. It preserves the logical rotary cursor. Repeat a row
  index to fork, omit one to drop or change padding side to realign. The old
  snapshot remains usable. Changing model weights invalidates prior snapshots.

## Reproduce the comparison

```shell
python examples/llava_batches.py
coai-bench llava-batches --device cpu --repeats 1
coai-bench llava-batches --device cuda --family llava_next --length 512 --steps 5 --tile-size 64 --query-chunk-size 128 --repeats 6 --seed 314 --output images.json
coai-bench llava-batches --device cuda --family llava_next_video --length 512 --steps 5 --tile-size 64 --query-chunk-size 128 --repeats 6 --seed 314 --output video.json
```

Use a separate process for each GPU run. Each capture uses six rotations
of the policy order, one CPU thread, FP32 random tiny models with identical
weights per family, PyTorch 2.5.1+cu121 and an RTX 3060 Laptop GPU.
The timed region starts with projected inputs and ends with all groups
resident. It includes runtime validation and output reordering. It excludes
host processing, planning, vision projection, text decoding and audit work.
Peak is the maximum extra CUDA allocated memory above each synchronized
baseline. Time is the median synchronized elapsed time over the six runs.

| Input | Policy | Prompt slots | Peak MiB | Time ms |
| --- | --- | ---: | ---: | ---: |
| Images | `sdpa_padded` | 10444 | 245.71 | 42.51 |
| Images | `sdpa_bucket` | 6920 | 123.44 | 41.32 |
| Images | `sdpa_individual` | 5061 | 4.59 | 43.09 |
| Images | `tiled_padded` | 10444 | 20.16 | 51.16 |
| Images | `tiled_bucket` | 6920 | 10.68 | 83.75 |
| Images | `tiled_individual` | 5061 | 4.59 | 77.33 |
| Video | `sdpa_padded` | 6732 | 106.10 | 47.88 |
| Video | `sdpa_bucket` | 4136 | 53.36 | 45.00 |
| Video | `sdpa_individual` | 2949 | 2.94 | 50.29 |
| Video | `tiled_padded` | 6732 | 12.94 | 50.43 |
| Video | `tiled_bucket` | 4136 | 6.79 | 67.47 |
| Video | `tiled_individual` | 2949 | 2.94 | 64.04 |

[Image trace](benchmarks/llava-batches-3060.json) · [Video trace](benchmarks/llava-video-batches-3060.json) · [Report checks](../tests/docs/test_llava_batch_reports.py)

All six policies in each trace use the same maximum KV allowance and
reserve five positions per row. Each slot costs 256 bytes. The images span
2611, 32, 1569 and 849 positions. The video workload spans 1683, 32, 385
and 849. Buckets cap the group size at two. The padded policy allows four.
Tiled calls limit attention to 128 query rows at a time and retain all
visible history. Singletons avoid padding and use the least temporary
memory here. Tiling reduces the padded peaks but can add considerable time.
These measurements apply to this small decoder and workload only.

## Correctness gates

For both padding sides, the harness compares logits, physical masks,
positions and each visible K and V plane to eager, unpadded raw-pixel
forwards. It checks the first greedy text token and every visible step
of a forced continuation. It pauses one request, introduces an interior
and a trailing hole, compacts the batch and resumes all four rows.
An additional untimed prefix replay edits the second image or a frame
in a six-frame clip. The image edit reuses three tiles and recomputes
the overview and one detail view. The clip edit reuses three projected
groups and recomputes one. Restoring the original hits all four prefixes.

Related work includes [Transformers batching guidance](https://huggingface.co/docs/transformers/en/main_classes/pipelines#pipeline-batching),
[the reference video model](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video)
and [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).
The [single-request experiment](anyres_queries.md) separates vision and
language reuse for a pair of images.
