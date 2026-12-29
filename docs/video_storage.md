# Staging frame fingerprints and storing contiguous KV spans

[Video prefix workload](video_prefix.md) · [Harness](../src/coai/harness/vlm/video_prefix.py) · [Raw measurements](benchmarks/video-storage-3060.json)

A high prefix hit rate can coexist with slow prefill. The cache still
needs to identify the images and deliver a privately owned KV snapshot.
This experiment changes the transfer and allocation strategy while
keeping the prompt, decoder, segmentation and eviction policy fixed.

## Try the two options separately

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor
from coai.generation import MultimodalPrefixCache

config = AutoConfig.for_model("smolvlm")
model = AutoModelForImageTextToText.from_config(config).eval()
prompt = SmolVLMProcessor(config)([[[1], torch.rand(6, 3, 16, 16), [5, 6]]])
cache = MultimodalPrefixCache(
    model, max_bytes=4 << 20, max_feature_bytes=64 << 10, block_size=16,
    media_staging_bytes=8 << 20, coalesce_kv=True,
)
cold = cache.prefill(prompt, namespace="session-A")
warm = cache.prefill(prompt, namespace="session-A")
assert warm.usage.computed_tokens == 0
torch.testing.assert_close(cold.logits, warm.logits)
```

- **Staging** groups adjacent live images into bounded CPU transfers.
  Each raw pixel tensor and its boolean mask still get their own content
  digests. The original [content format](../src/coai/generation/prefix/plan.py)
  includes dtype, shape and grid. Strides and padding do not supply identity.
  Only SmolVLM and Idefics3 expose this planner. Zero selects scalar hashing.
  A frame larger than the scratch target is handled individually. The target
  excludes source tensors, contiguous conversion workspaces and scalar fallback.
- **Spans** pack adjacent new blocks from one decoder invocation and gather
  their boundary vectors in one operation. The logical tree still indexes
  each block with its parent and namespace. A prefix may end in the middle
  of a span. An issued snapshot contains only the matched columns and owns
  its storage. A surviving partial span is compacted after eviction, so
  discarded columns cannot remain pinned by a short view. The packing target
  is 16 MiB, with an exception for a single indivisible block. Temporary
  copies during compaction can increase peak memory.
- Both settings are opt-in. Spans require dense full-history KV with common
  shapes and dtypes. Keep independent edges for recurrent states, per-layer
  windows, or frequent eviction that would repeatedly shorten long spans.

The design follows the parent-qualified keys in
[vLLM](https://docs.vllm.ai/en/latest/design/prefix_caching/) and the
prefix-sharing principle in [SGLang](https://arxiv.org/abs/2312.07104).
[Storage tests](../tests/generation/test_prefix_spans.py) inspect backing
allocations, mutate old snapshots and simulate failed compaction.

## Reproduce the four-way comparison

```sh
coai-bench video-prefix --compare-storage --family smolvlm --device cuda --dtype bfloat16 --position-bucket-policy legacy_fp32 --frames 32 --windows 8 --stride 4 --text-length 1024 --max-bytes 4194304 --max-feature-bytes 65536 --media-staging-bytes 8388608 --repeats 10
```

Repeat with `--family idefics3`. For a single treatment, replace
`--compare-storage` with `--coalesce-kv` and keep the staging argument.
The Python entry point is `coai.harness.compare_video_storage`.

The audit checks each layer before and after answer decoding, teacher-forced
logits, answer loss, physical storage, logical counters and encoder work.
The timed pass uses four new stores per trial. It rotates the order of five
methods, including direct prefill, for each request. Every policy occupies
each position twice in ten trials. Reported medians are computed over
whole traces. CUDA is synchronized before and after each prefill. An extra
instrumented replay measures exclusive phase times and call counts. Its
barriers change the launch schedule, so these durations are diagnostic.

## Results

RTX 3060 Laptop GPU, Torch 2.5.1+cu121, BF16, SDPA, seed 17, random tiny
models. Each trace contains 15 requests with 32 frames per window. The
table gives median trace wall time in milliseconds. Direct prefill starts
from pixels for each request.

| Family | Direct | Original cache | Staging only | Spans only | Both | Reduction vs original cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLM | 271.95 | 452.80 | 371.96 | 329.28 | 247.98 | 45.2% |
| Idefics3 | 267.05 | 448.00 | 369.91 | 325.53 | 241.40 | 46.1% |

Both options together beat the original cache in ten of ten paired trials
for each family. Every cache variant restored 15,125 of 18,300 tokens,
encoded 63 frames, and agreed with direct prefill and decoding at all
60 supervised positions. The maximum observed logit and KV errors were
zero. The control and treatments ran in the same process. Earlier runs on
the [original workload](video_prefix.md) had different direct times. Avoid
comparing absolute timings across runs or extrapolating to large weights.
