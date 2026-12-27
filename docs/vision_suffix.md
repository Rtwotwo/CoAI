# Share image projections across independent prompts

Use this path for a live image-to-text model answering different questions
about the same visual inputs. For a single image with no reuse, keep the
default policy until you have profiled it. The weights, generation API and
checkpoint layout are unchanged.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

torch.manual_seed(314)
config = AutoConfig.for_model("qwen3_vl")
model = AutoModelForImageTextToText.from_config(config).eval()
engine = ContinuousBatcher(
    model, ContinuousLimits(8 << 20, max_active=4),
    decode_backend="paged", page_size=8,
    share_prefix_pages=True, direct_suffix=True, batch_shared_prefill=True,
    batch_suffix=True, batch_vision=True, max_vision_batch_images=2,
    vision_cache_bytes=1 << 20, max_namespace_vision_bytes=512 << 10,
)
a, b = torch.rand(3, 16, 16), torch.rand(3, 16, 32)
try:
    for wave in range(2):
        for i, image in enumerate((a, b, a.clone())):
            # Different first tokens prevent reuse of language prefix pages.
            row = [[44 + wave * 3 + i], image, [51, 52]]
            engine.submit(f"{wave}.{i}", row, namespace="album",
                          max_new_tokens=2, stop_token_ids=())
        while not engine.idle:
            for event in engine.step():
                print(event.request_id, event.token_id)
    work = engine.vision_info()
    assert (work.batches, work.misses, work.coalesced, work.hits) == (1, 2, 1, 3)
finally:
    engine.clear_namespace("album")
assert engine.vision_info().tensor_bytes == 0
```

The [example](../examples/vision_suffix.py) uses a live text parent and
tests both waves against serial projection. For CUDA, move the model to
the GPU before construction, use `decode_backend="paged_cuda"` and keep
the submitted inputs on the CPU.

## Deployment controls

- Set `batch_vision=True` on a shared paged batcher with direct suffix
  reads. Enable `batch_shared_prefill` to group cold rows and
  `batch_suffix` to group compatible partial hits. Identical complete
  prompts can be collapsed by the scheduler before the tower sees them.
- By default `vision_cache_bytes=0` deduplicates within one group and
  discards the projections. A positive budget retains compact pre-fusion
  matrices. This budget is **additional** to the KV pool, queued CPU
  inputs, model, temporary activations, allocator overhead and metadata.
  An oversized entry bypasses storage. Set `max_namespace_vision_bytes`
  to cap a tenant's share of the global LRU. A ceiling reserves no space.
- Bound tower calls with `max_vision_batch_images` (default 8). Start
  with 1 on memory-constrained devices. This caps inputs per call, not
  patches, bytes or simultaneous decoder activations. Also bound image
  dimensions, waiting bytes, active rows and prefill tokens. Budget for
  cold misses even when most traffic hits the cache.
- Bind one scheduler to one model revision, device, stream and owner.
  Derive namespaces from authenticated session state outside the model.
  Never let unrelated tenants share a namespace. Use `clear_namespace`
  to cancel work and evict retained tensors. This releases ownership
  without promising physical memory erasure. Call `reset()` after a
  model or execution policy change. It discards pending requests too.
- A failed encoder group publishes no matrices on shape, device or
  non-finite validation failure. Persistent mode checks finiteness once
  per group before insertion. Valid features may survive decoder failure.
  Deliver the already committed tokens in `AdmissionError.events` once.
  Retry a transient failure with `step()`, or cancel the failed requests.
  Avoid retry loops on invalid model output.

## Identity and counters

To limit a single encoder call, set [byte and patch limits](vision_budget.md)
alongside the image count. Read `engine.vision_work_info()` for physical
encoder work and `engine.vision_info()` for retained projections and reuse.

The [projection layer](../src/coai/generation/vision_suffix.py) uses the
native planner's processed content keys. Geometry and relevant masks stay
part of each family's identity. Anchoring a question at another position
changes its KV key while leaving an independent projection reusable.
A new prompt can still stage pixels on the device for native validation
during submission under the default policy. Enable
[CPU planning](host_planning.md) to avoid this transfer. A hit skips
encoding and pixel staging **during
execution**. The two costs are included in the measurements below.

| Family | Independent unit and assembly |
| --- | --- |
| Llama 4, InternVL | Native tile including overview. CUDA BF16 Llama 4 keeps singleton execution where required. |
| LLaVA | Fixed tower input, projected before text fusion. |
| LLaVA-NeXT | One image with its actual crop count and original dimensions. Preserve unpadding and row separators. |
| Idefics3, SmolVLM | One image with its pixel attention mask. |
| Mistral 3, Ministral 3 | One image with its own height and width. Restore native image sizes. |
| Qwen2.5-VL, Qwen3-VL | Flattened patches per grid. Rebuild row-local rotary positions. Retain every Qwen3 DeepStack tap with its token. |

`vision_info()` counts resident units and payload bytes separately from
decoder pages. A missing unit contributes one miss and additional uses
in that group count as coalesced. Every use of a resident matrix counts
as a hit. A decoder page hit that skips the image contributes no tower
work. Calls include successful singleton encodes. The number of calls
can differ from the number of decoder batches. An explicit clear keeps
cumulative counters, a reset rebuilds both stores.

## Verify a released checkpoint

The [verification tool](../tools/verify_smolvlm_vision.py) checks file
digests for [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3).
Use a local checkpoint directory and new output paths. Generate the
[reference](benchmarks/smolvlm-vision-reference.json) with Transformers
4.57.3 on CPU or replay the included one directly.

```sh
python tools/verify_smolvlm_vision.py ./checkpoint --make-reference --output reference.json
python tools/verify_smolvlm_vision.py ./checkpoint --reference docs/benchmarks/smolvlm-vision-reference.json --device cuda --repeats 5 --output result.json
```

[Recorded run](benchmarks/smolvlm-vision-3060.json) on an RTX 3060 Laptop
GPU, FP32, PyTorch 2.5.1+cu121. Both methods use the same packed language
decoder and reuse 128 tokens per edit. A text parent stays active while
two groups of four requests use two repeated color images in different
orders. Each sample starts a fresh engine. Five alternating repetitions
follow one warmup per method. Times start at submission and include the
parent decode. Peak memory is the largest increase in allocated CUDA
tensor memory over the pre-wave baseline through the first step.

| Wave | Projection policy | First step, median ms | Whole wave, median ms | First peak MiB |
| --- | --- | ---: | ---: | ---: |
| Cold | Serial | 691.93 | 973.21 | 46.54 |
| Cold | Batched, retention enabled | 471.38 | 732.81 | 91.00 |
| Warm | Serial | 697.43 | 968.63 | 46.54 |
| Warm | Resident projections | 315.43 | 573.44 | 24.37 |

The two projections occupy 288 KiB. The first wave invokes the tower
once, the second wave records four hits and zero calls. All 41 token IDs
match the independent reference, including nine parent emissions. Maximum
absolute log-probability error is 2.19e-5. The task checks numerical
behavior on a narrow fixture. It does not measure answer quality or
predict performance on arbitrary images.

## Compare ten architectures

```sh
python examples/vision_suffix.py
coai-bench vision-suffix --family llama4 --repeats 1
coai-bench vision-suffix --family qwen3_vl --device cuda --length 512 --steps 4 --page-size 7 --repeats 5 --output trace.json
```

The [raw reports](benchmarks/vision-suffix-3060.json) use random FP32
models, 512 shared text tokens, four edits with two unique images and
tails of 1, 7, 23 and 47 tokens. Both policies pack the decoder suffixes
and retain zero vision bytes. The timer includes submission, parent
decode, edit admission, cancellation and four more generated tokens per
edit. First-step peaks use KiB. Each pair lists serial then batched.
Run alone on the device since allocator peaks are process-wide.

| Family | Serial KiB | Batch KiB | Serial first ms | Batch first ms | Serial total ms | Batch total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 1069.5 | 1071.5 | 135.37 | 82.72 | 200.79 | 142.79 |
| `internvl` | 1343.0 | 1343.0 | 107.09 | 79.16 | 163.71 | 131.33 |
| `llama4` | 1068.0 | 1076.0 | 191.86 | 134.62 | 353.15 | 296.83 |
| `llava` | 1077.0 | 1086.5 | 142.81 | 96.61 | 196.54 | 157.71 |
| `llava_next` | 1141.0 | 1202.5 | 123.62 | 75.32 | 172.56 | 125.53 |
| `ministral3_vl` | 432.0 | 432.0 | 142.15 | 87.94 | 188.08 | 138.87 |
| `mistral3` | 431.5 | 431.5 | 160.14 | 98.88 | 211.01 | 154.30 |
| `qwen2_5_vl` | 1310.0 | 1310.0 | 152.98 | 114.04 | 211.51 | 176.18 |
| `qwen3_vl` | 1122.5 | 1118.5 | 162.46 | 100.40 | 233.48 | 185.85 |
| `smolvlm` | 1069.5 | 1071.5 | 153.43 | 91.22 | 214.41 | 144.37 |

Related material includes [packed edits](packed_suffix.md),
[shared KV pages](shared_pages.md), [vLLM media processing](https://docs.vllm.ai/en/latest/design/mm_processing/)
and [content-aware caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).
