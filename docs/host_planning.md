# Plan image prompts on the CPU

When a new question contains a previously seen image, the scheduler can
validate and hash the processed CPU input **before** copying any pixels
to the model. The optional host policy is available for Llama 4, LLaVA,
LLaVA-NeXT, InternVL, Qwen2.5-VL, Qwen3-VL, SmolVLM, Idefics3, Mistral 3
and Ministral 3. It works with shared pages, with or without a separate
[vision cache](vision_suffix.md).

For follow-up questions about the same image, [register the processed
CPU input](prepared_images.md) to reuse its expansion and media fingerprints.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

torch.manual_seed(314)
model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llava")).eval()
server = ContinuousBatcher(
    model, ContinuousLimits(8 << 20, max_active=2), decode_backend="paged",
    page_size=8, share_prefix_pages=True, plan_on_cpu=True,
    direct_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20,
)
picture = torch.rand(3, 16, 16)
try:
    for n in range(2):
        server.submit(str(n), [[41 + n], picture, [43]], namespace="album",
                      max_new_tokens=2, stop_token_ids=())
        while not server.idle:
            for event in server.step():
                print(event.request_id, event.token_id)
    assert server.vision_info().misses == server.vision_info().hits == 1
finally:
    server.clear_namespace("album")
```

For a GPU model use `decode_backend="paged_cuda"` and submit CPU images.
Keep the model in evaluation mode on its owning stream. See the
[Mistral 3 example](../examples/host_planning.py) for two simultaneous
edits sharing an active parent's KV.

## What moves

1. `submit` runs the native processor and owns a contiguous CPU snapshot.
   It enforces waiting bytes, token budgets and the full singleton contract.
   The default `plan_on_cpu=False` collates a new prompt on the model's
   device. The host path feeds the same native planner its CPU snapshot
   and the tower's actual configuration and dtype. No cloned model or
   global device switch is involved. Direct model calls retain their
   original device requirements.
2. The [page index](../src/coai/generation/shared_pages.py) stores immutable
   keys, legal boundaries and image span metadata. The queued request owns
   the tensors. A plan alone never grants a page lease. Admission checks
   residency after any cancellation or eviction. Reusing an image under a
   different namespace cannot reuse the original namespace's pages.
3. On a partial match [suffix assembly](../src/coai/generation/vision_suffix.py)
   transfers new IDs and whole unmatched images. It tracks Qwen grids and
   patch offsets separately, trims AnyRes padding, repacks the actual
   Pixtral canvases and preserves masked pixels and Llama 4's physical mask.
   With vision retention enabled only uncached units need tower inputs.
   Decoding, restored attention masks and output reads can still transfer data.
4. CPU work still includes image processing, snapshot ownership and content
   hashing. Plan for this cost even with a high rate of projection hits.
   Keep device planning when it performs better on the workload.

## Reproduce the audit

```sh
python examples/host_planning.py --device cuda
coai-bench host-planning --family llama4 --repeats 1
coai-bench host-planning --family qwen3_vl --device cuda --length 512 --steps 4 --page-size 7 --repeats 5 --output trace.json
python tools/verify_smolvlm_planning.py ./checkpoint --reference docs/benchmarks/smolvlm-vision-reference.json --device cuda --repeats 5 --output real.json
```

Use an unused output path and the [pinned SmolVLM checkpoint](vision_suffix.md#verify-a-released-checkpoint).
Timing runs synchronize at phase boundaries. A **separate untimed replay**
uses the [transfer probe](../src/coai/harness/kv/prefix_planning.py) for
logical source bytes of explicit CPU/CUDA copies and scalar reads visible
to PyTorch's dispatcher. Inference and regular tensors may dispatch
different operators for the same copy. The probe covers both. It cannot
count private transfers inside custom kernels, driver staging or every
implicit synchronization. Use a hardware profiler for bus utilization.

## SmolVLM-256M-Instruct

[Raw measurements](benchmarks/smolvlm-planning-3060.json) on an RTX 3060
Laptop GPU with PyTorch 2.5.1+cu121 and FP32. One active parent, four
edits per wave, two distinct images, 128 matched tokens per edit. The
second wave changes the text and reuses the projections. Both policies
use the same vision budget and packed decoder. Times are individual
medians in milliseconds over five alternating pairs after warmup.

| Wave | Planner | Submit | First execution | Through first output | Entire wave |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold | Device | 176.86 | 565.50 | 752.46 | 1242.60 |
| Cold | CPU | 185.24 | 584.85 | 776.06 | 1244.34 |
| Warm | Device | 176.46 | 345.10 | 519.25 | 983.46 |
| Warm | CPU | 171.48 | 321.85 | 492.07 | 953.16 |

For each wave the default submissions copied 13,639,012 bytes to CUDA
and 13,639,020 bytes back. Host submissions recorded zero in both
directions. First execution uploaded 6,821,504 bytes cold and 5,760
bytes warm under **both** policies. All 41 greedy tokens matched the
[Transformers reference](benchmarks/smolvlm-vision-reference.json) in
every replay. Maximum absolute log-probability error was 2.19e-5.
Cold end-to-end time increased slightly in this run. This fixture tests
transfer behavior and numerical agreement on two color images.

## Ten small models

[Random FP32 fixtures](benchmarks/host-planning-3060.json) use a 512-token
text prefix, seven-token pages and four edits with tails of 1, 7, 23 and
47 tokens. The parent is re-created for each wave, keeping only the vision
projections. Total time includes cancellation and four more decode steps.
The byte column shows the baseline warm upload during submission. Host
submission recorded zero bytes in both directions. All other columns
are medians in ms. D denotes the device policy and H denotes host planning.

| Family | Upload B | Cold submit D | H | Cold total D | H | Warm submit D | H | Warm total D | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 32626 | 38.76 | 24.74 | 145.80 | 120.83 | 35.46 | 22.31 | 127.10 | 110.13 |
| `internvl` | 31674 | 40.40 | 26.17 | 160.46 | 134.22 | 37.02 | 22.88 | 145.08 | 114.71 |
| `llama4` | 31710 | 46.12 | 31.30 | 338.26 | 312.80 | 48.81 | 32.13 | 350.62 | 323.23 |
| `llava` | 32034 | 36.95 | 25.69 | 145.61 | 150.51 | 37.79 | 24.61 | 144.38 | 131.05 |
| `llava_next` | 57394 | 44.03 | 25.47 | 136.39 | 117.05 | 40.74 | 28.39 | 131.47 | 112.80 |
| `ministral3_vl` | 37954 | 37.05 | 24.76 | 146.33 | 138.55 | 37.18 | 26.67 | 134.33 | 124.61 |
| `mistral3` | 37954 | 36.50 | 22.65 | 141.69 | 152.35 | 35.48 | 24.10 | 112.87 | 118.74 |
| `qwen2_5_vl` | 56418 | 34.60 | 22.23 | 145.80 | 131.99 | 33.68 | 20.84 | 126.93 | 110.19 |
| `qwen3_vl` | 56418 | 33.97 | 27.18 | 195.09 | 198.75 | 45.57 | 25.92 | 161.50 | 161.39 |
| `smolvlm` | 32626 | 36.79 | 27.93 | 136.36 | 139.69 | 35.43 | 24.81 | 129.05 | 119.76 |

The native processing contracts follow each family's source files. See
also [vLLM multimodal processing](https://docs.vllm.ai/en/latest/design/mm_processing/)
and [content-aware prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).
