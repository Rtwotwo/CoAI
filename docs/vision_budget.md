# Limit vision encoder work during multimodal prefill

A request with four images can need one small encoder call or a large
padded canvas. Use these limits when the number of images alone does not
predict the work. If memory already fits, measure time to first token
before enabling smaller calls.

```sh
python examples/vision_budget.py
coai-bench vision-budget --family mistral3 --length 512 --repeats 1
```

The [example](../examples/vision_budget.py) uses an untrained Mistral 3
with a Pixtral encoder. Four FP32 RGB images alternate between 8 × 32 and
32 × 8. Packing them together requires 49,152 bytes for four 32 × 32
slots. Packing the two landscapes together and the two portraits together
needs 6,144 bytes per call. Total input falls to 12,288 bytes. The second
question edits a token before the images and reuses four projections
and 32 text tokens.

## Set independent limits

LLaVA-NeXT can also [split an individual AnyRes image](anyres_budget.md)
with `max_vision_batch_tiles`. Without that option one complete image
must still fit.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("mistral3")).eval()
server = ContinuousBatcher(
    model, ContinuousLimits(8 << 20, resident_bytes=2 << 20),
    decode_backend="paged", share_prefix_pages=True, direct_suffix=True,
    batch_vision=True, max_vision_batch_images=8,
    max_vision_batch_bytes=6144, max_vision_batch_patches=32,
    vision_cache_bytes=1 << 20,
)
try:
    row = [[41], torch.rand(3, 8, 32), [42], torch.rand(3, 32, 8), [43]]
    server.submit("ask", row, namespace="album", max_new_tokens=2, stop_token_ids=())
    while not server.idle:
        for event in server.step():
            print(event.token_id)
    print(server.vision_work_info())
finally:
    server.clear_namespace("album")
```

The two new limits default to `None`. Each accepts a positive integer
and enables [CPU planning](host_planning.md). The existing image-count
limit still applies. A single unit that exceeds either ceiling raises
`BufferError` at submission, before the request owns queue space. This
also applies to a potential hit because eviction can happen before
admission. Increase the limit or resize the input before retrying.

| Family | One independently scheduled unit | Charged work |
| --- | --- | --- |
| Mistral 3, Ministral 3 VL | One processed image | The largest height and width in the call set the convolution canvas for every image |
| Qwen2.5-VL, Qwen3-VL | One packed image | Each temporal-spatial patch row counts once before spatial merging |
| Idefics3, SmolVLM | One processed image | RGB and pixel mask bytes, including invisible regions, plus complete convolution windows |
| LLaVA | One CLIP input | Processed crop and patch grid |
| LLaVA-NeXT | One image and all its AnyRes crops | The base crop and actual detail crops, excluding unused queue slots |
| InternVL, Llama 4 | One tile | Each encoded detail tile or thumbnail has its own cost |

The [planner](../src/coai/generation/vision_budget.py) runs on distinct
projection misses within one namespace. It never mixes input dtypes. For
additive costs it takes the longest fitting prefix. For ragged Pixtral
inputs it compares arrival order and stable aspect-ratio order. Dynamic
programming minimizes calls, then total bytes, then total patches within
each ordering. It keeps arrival order on equal costs. For *n* misses and
an image limit *k*, the two scans cost O(nk) time after sorting and O(n)
extra space. This search does not cover all permutations. The uncapped
path retains the original order within each dtype. Precision policies
that require a single tile per call still take precedence.

[Vision fusion](../src/coai/generation/vision_suffix.py) scatters each
result back to its original position before assembling the prompt.
Repeated images share one projection while retaining their own language
positions. If a later call fails, completed encoder work remains visible
and the failed group publishes no partial feature entries.

## Read the counters

- `vision_work_info()` is an immutable snapshot of successful encoder
  calls since reset. It reports physical units, total and peak input
  bytes, total and peak patch positions and inter-image padding. A cache
  hit adds zero. Clearing a namespace leaves the work history intact.
- `vision_info()` reports [retained projection bytes and cache hits](vision_suffix.md).
  `page_info()` reports language KV reuse. These stores have their own limits.
- The byte limit covers packed source pixels and pixel masks before
  model-internal casts. CPU geometry, weights, activations, output
  features, language KV and allocator overhead remain separate. For
  registered inputs, [shared queue planning](image_planning.md) can
  also avoid a temporary CPU join at submission.

## Reproduce the CUDA measurements

The [ten-family replay](benchmarks/vision-budget-3060.json) uses small
random FP32 models, a 512-token shared question, four images, seven-token
pages and four additional decode steps after admission. Both policies
receive a warmup followed by six alternating pairs on an RTX 3060 Laptop
GPU. The warm edit reuses 511 text tokens and all distinct projections.
Every emitted token matched. The maximum selected log-probability
difference was 1.91e-6. All ten families had the same incremental peak
through the first token under both policies. The extra calls increased
median cold latency in this workload.

```sh
coai-bench vision-budget --family mistral3 --device cuda --length 512 --steps 4 --page-size 7 --repeats 6 --seed 314 --output mistral-budget.json
```

The second experiment uses the released
[SmolVLM-256M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
in FP32. The cold request contains red, blue and red images. Two distinct
512 × 512 canvases are encoded. A repeated image shares its projection.
Each 16 × 16 pixel patch contributes one position. Each image carries
3,145,728 RGB bytes and 262,144 mask bytes.

| Encoder policy | Largest input | Peak patches | Extra CUDA peak through first token | Median time to first token |
| --- | ---: | ---: | ---: | ---: |
| One paired call | 6.50 MiB | 2,048 | 91.00 MiB | 318.35 ms |
| Two single-image calls | 3.25 MiB | 1,024 | 46.14 MiB | 353.61 ms |

[Raw timings](benchmarks/smolvlm-vision-prefill-3060.json) cover six
alternating pairs after one warmup per policy. Fresh engines use identical
live allocations before submission. Measurement starts after registration
and pool creation and ends after the first token. The table reports the
maximum extra PyTorch allocation across trials. This excludes reserved
allocator memory. The split reduced this peak by 49.3% and increased
median time to first token by 11.1%. Absolute times depend on the machine.

A [separate numerical replay](benchmarks/smolvlm-vision-budget-3060.json)
records four three-image orders. All 32 greedy tokens matched the
[independent Transformers 4.57.3 reference](benchmarks/smolvlm-multi-image-reference.json).
The maximum absolute difference between policies across 32 × 49,280 logits
was 2.20e-5 or less. Both reused 0, 32, 114 and 114 tokens in order.
The reference itself answers blue for the red-blue-red prompt. This
checks inference parity and cannot establish visual task accuracy.

Run each measurement in a dedicated process with the local checkpoint
directory in place of MODEL_DIR. The verifier checks file hashes and
refuses to overwrite an existing report.

```sh
python tools/verify_smolvlm_multi_image.py MODEL_DIR --reference docs/benchmarks/smolvlm-multi-image-reference.json --device cuda --compare-budget --output scores.json
python tools/verify_smolvlm_multi_image.py MODEL_DIR --reference docs/benchmarks/smolvlm-multi-image-reference.json --device cuda --benchmark-budget --output cold.json
```

## Implementation references

- [Pixtral patch embedding and per-image cropping](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py)
- [Qwen3-VL packed patches](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
- [LLaVA-NeXT crop merging](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py)
- [vLLM encoder cache management](https://docs.vllm.ai/en/latest/api/vllm/v1/core/encoder_cache_manager/)
