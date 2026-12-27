# Paged image-to-text decoding

The [continuous scheduler](continuous.md) supports three decode paths.
All use the original model for image encoding and prefill. The selection
is local to the engine and leaves weights and saved configs unchanged.

This guide covers private leases. For repeated image prompts, see
[shared prompt pages](shared_pages.md) for the opt-in unified pool,
its distinct accounting rules and a paired benchmark.

| `decode_backend` | Active KV | Use |
| --- | --- | --- |
| `packed` (default) | One reservation per live row, temporary left padding for groups | Existing model decode |
| `paged` | Fixed pool with per-row page IDs | PyTorch reference on CPU or CUDA |
| `paged_cuda` | Same fixed pool | Native split attention and append on NVIDIA CUDA |

## Quick start

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

cfg = AutoConfig.for_model("qwen3_vl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
limits = ContinuousLimits(max_kv_bytes=4 << 20, resident_bytes=1 << 20, max_active=3)
engine = ContinuousBatcher(model, limits, decode_backend="paged", page_size=16)
image = torch.rand(3, 16, 32)
for name, question in [("detail", [31, 32]), ("summary", [33] * 36)]:
    engine.submit(name, [image, question], namespace="demo", max_new_tokens=4)
while not engine.idle:
    for token in engine.step():
        print(token.request_id, token.token_id, token.finish_reason)
print(engine.pool_bytes, engine.info().active_kv_bytes)
engine.clear_namespace("demo")
```

For a local trained model use `AutoModelForImageTextToText.from_pretrained(path)`
and the corresponding processor's image conventions. For NVIDIA execution,
move the model to CUDA before constructing the batcher and set
`decode_backend="paged_cuda"`. The [example](../examples/paged_continuous.py)
runs both engines with identical weights and tests cancellation and replay.

The CUDA path needs an NVIDIA driver and the matching NVRTC library.
The first invocation compiles the bundled sources for the current device
and precision. Warm up the actual model before handling traffic. The
backend accepts FP32, FP16 or BF16, up to 256 channels per head and fewer
than 2³¹ elements per K or V plane. Explicit CUDA selection fails on an
incompatible device. Keep the model on one stream and disable autocast.
See the [ownership and error contract](continuous.md#integration-contract).

## Capacity and recovery

Let U be `kv_bytes_per_token(model)` from `coai.generation.prefill_inputs`,
S the page size, P the expanded prompt length and T the generation limit.
A physical page holds S columns at every layer. Each column holds the
unreplicated key and value heads. GQA shares these across query groups.

- The pool holds `(max_kv_bytes - resident_bytes) // (S * U)` full pages.
  `pool_bytes` includes unassigned pages. The pool remains allocated
  after the final token or a reset. Release the engine to drop its storage.
- A request reserves `ceil((P + T - 1) / S)` pages before it enters
  active decode. The prompt logits already predict token one. The final
  token never needs another input column. `info().active_kv_bytes`
  counts leased pages and `info().used_kv_bytes` counts live columns.
  These two numbers are subsets of pool capacity.
- Keep space for the dense prefill snapshot, images, logits and workspaces.
  The admission check still considers the padded prefill rectangle.
  `max_decode_tokens` counts the sum of actual lengths including the new
  columns for paged groups. Packed groups also count leading padding.
- Each group uploads the past lengths and physical page IDs once for all
  layers. The native [CUDA kernel](../src/coai/kernels/cuda/paged_step.cu)
  reads only the visible history. One warp per KV head writes the new
  column. All query heads read that token from the projection directly.
  The merge uses FP32 softmax statistics. The reference gathers one row
  at a time. At admission each prompt is copied into private pages,
  including a prompt served from the resident prefix store.
- The [arena](../src/coai/generation/page_arena.py) publishes a new cursor
  only when all decode groups succeed. A retry overwrites unpublished
  columns. Failed prefill groups return provisional pages. Cancelled pages
  become immediately reusable by the same stream. Freed memory is not
  scrubbed. Namespace isolation is logical and the caller must enforce
  authorization. Never expose internal pool storage to clients.

Llama 4 uses physical lengths for fixed chunks and NoPE temperature.
Qwen vision encoders can advance the logical RoPE cursor by fewer
positions than the number of image slots. The scheduler preserves both
quantities independently. Only full-history caches are supported. The
shared [prefill restrictions](prefill.md) still apply.

## Reproduce the measurements

```sh
python examples/paged_continuous.py --device cuda
coai-bench paged-continuous --family llama4 --device cuda --lengths 97 512 1024 --steps 8 --page-size 16 --repeats 3 --output trace.json
```

Use an unused output path and a dedicated GPU process. The
[raw report](benchmarks/paged-continuous-3060.json) records every
request's expanded width, output tokens, scores, pool size and peaks.
Each family uses a tiny random FP32 model, seed 314, a single RTX 3060
Laptop GPU and PyTorch 2.5.1+cu121. The harness extends the synthetic
configuration's context limit if necessary. It checks identical greedy
tokens and close log probabilities before accepting a measurement.

Three image prompts enter together. Each emits one untimed prefill token
and eight timed decode tokens. There is no resident prefix cache in this
comparison. The benchmark warms up each backend, alternates execution
order and divides each median of three synchronized decode intervals
by eight. The last step includes request retirement. Peak MiB is the
maximum allocation during decode above the loaded model baseline,
including the full pool or live slots. The JSON also records the extra
bytes above post-prefill residency. Prefill, compilation and model
weights are excluded from the table.

| Model type | Packed ms/step | CUDA pages ms/step | Packed peak MiB | CUDA pages peak MiB |
| --- | ---: | ---: | ---: | ---: |
| `idefics3` | 13.882 | 9.545 | 7.746 | 3.026 |
| `internvl` | 14.979 | 9.307 | 7.763 | 4.030 |
| `llama4` | 30.020 | 22.277 | 4.767 | 1.524 |
| `llava` | 12.854 | 7.776 | 2.889 | 0.778 |
| `llava_next` | 12.308 | 8.097 | 2.955 | 0.790 |
| `ministral3_vl` | 11.697 | 8.405 | 5.429 | 1.534 |
| `mistral3` | 11.665 | 7.594 | 5.428 | 1.533 |
| `qwen2_5_vl` | 11.344 | 8.369 | 5.426 | 2.520 |
| `qwen3_vl` | 15.691 | 12.223 | 7.356 | 2.287 |
| `smolvlm` | 13.166 | 8.458 | 5.414 | 1.525 |

The result depends on history lengths, page size, pool budget and model
shape. A large idle pool can raise total memory consumption. These
measurements cannot establish production throughput or latency for a
pretrained checkpoint.

## Verify a wheel offline

The [catalog verifier](../tools/verify_catalog.py) ships in the source
archive. Run it using a Python environment containing the installed wheel.
The isolated interpreter prevents the checkout from shadowing the package.

```sh
python -I tools/verify_catalog.py --output catalog.json
python -I tools/verify_catalog.py --family gpt --max-parameters 0
```

It resolves task classes and checks configuration round trips and meta
backbones. By default it also constructs CPU backbones of up to 25 million
parameters, comparing state shapes and checking finite parameters.
A zero limit selects meta-only verification. Use model-specific reference
tests to verify checkpoint values and forward outputs.

## References

- [PagedAttention and logical block mapping](https://arxiv.org/abs/2309.06180)
- [FlashAttention-2 work partitioning](https://arxiv.org/abs/2307.08691)
- [Online normalizer calculation](https://arxiv.org/abs/1805.02867)
- [FlashInfer batched attention](https://docs.flashinfer.ai/api/attention.html)
