# Reuse one image across Llama 3.2 Vision requests

A gallery assistant may answer questions about A and B, then B and A,
then show C after a follow-up question. [MllamaImageCache](../src/coai/inference/mllama.py)
keeps an image's projected cross-attention keys and values. Each question
gets new image slots, a new visibility mask and a fresh text prefill.

[Runnable example](../examples/mllama_image_reuse.py) ·
[Evaluation harness](../src/coai/harness/vlm/image_reuse.py) ·
[Reference checks](../tests/reference/test_mllama_parity.py) ·
[Raw and registered image measurements](mllama_snapshots.md)

## Use the cache

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import MllamaImageCache

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("mllama")).eval()
bank = MllamaImageCache(model, max_bytes=128 << 10, max_namespace_bytes=64 << 10)
a, b, c = torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 32, 16)
bank.prepare([[a, b, [3, 4]]], namespace="team")
rows = [[[1], b, a, [3], c, [5]], [a, [7], b, [9]], [[6, 8]]]
logits, cache = bank.prefill(rows, namespace="team")
assert cache.last_route.sum(1).tolist() == [2, 1, 0]
assert (bank.info().hits, bank.info().misses) == (4, 3)
bank.clear("team")
tail, advanced = model.decode(torch.tensor([[10], [11], [12]]), cache)
assert advanced.memory is cache.memory
```

Token lists use ordinary output IDs. Supply normalized CHW tensors, including
any task-specific resizing and normalization required by your checkpoint.
The [processor](../src/coai/models/vlm/mllama/processing_mllama.py)
fits each tensor to a tiled canvas. The first image determines the processing
device and packed dtype. For CPU inputs only missing canvases need to move
to the GPU. For CUDA inputs hashing reads the processed tiles on the host.
Resizing on different devices can change the last bits of interpolated pixels.
Use the same preprocessing device when comparing answers.

For a fixed collection already prepared in the required order, keep the
[ordinary visual memory](mllama.md) and call `processor.questions`. This avoids
rehashing media. For changing subsets or interleaved text use the bank.
A fresh model starts with closed visual gates. The runnable example opens
them to make the comparison sensitive to image content.

## Ownership and visibility

The [Meta implementation](https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py)
processes each image independently, while tiles from one image interact.
The CoAI cache therefore encodes full individual canvases. Its key covers
the namespace, processed pixel bytes, dtype, shape, aspect ratio ID and real
tile count. This separation follows the distinction between media processing
and text placement in [vLLM](https://docs.vllm.ai/en/stable/design/mm_processing/).
The cache and its measurements are local CoAI implementations.

- An image's stored payload in bytes is
  `2 × cross layers × KV heads × head width × real tiles × patches per tile × element bytes`.
  By default each occurrence gets its own request columns, even if two occurrences share a key.
  Unreachable columns are zero, including in full-grid mode. Compare only active
  patches to a direct projection, where padding can contain bias values.
- In the first row above, token 1 sees no image, token 3 sees B and A,
  and token 5 and its answer see C directly. Text history can still carry
  information about earlier groups. The second answer sees B. The third
  has no direct image access. A caller may further restrict the prompt's
  `cross_attention_mask`. The model rejects access to future or absent images.
- Use an application-controlled namespace per trust boundary. The global
  and per-namespace byte ceilings apply to retained tensors. An oversized
  image bypasses retention. `max_encode_batch` bounds the number of distinct
  misses per vision call. A zero-byte store still combines duplicate misses
  within one call. `info()` counters survive clearing.
- `MllamaBatcher.score(rows, answers, image_cache=bank, namespace="team")`
  uses the same cache across buckets. Its `max_kv_bytes` applies to each
  prompt snapshot. Count the bank, active prompts, candidate buffers and
  workspace separately when planning device memory.
- A change in a tracked model tensor, device or compute policy invalidates
  resident entries at the next lookup. Avoid concurrent weight updates and
  writes through `.data`. Construct weights outside inference mode. Use
  native, uniform KV precision. CUDA entries record a producer event and
  register readers before eviction. Synchronize request-owned tensors
  yourself when transferring a live prompt to another stream.

## Register images once

To keep processed tiles across changes in the KV cache, allocate a separate
CPU budget. [Run the gallery example](../examples/mllama_snapshots.py) with
`python examples/mllama_snapshots.py`. The following snippet uses the
same model and normalized CPU tensors as the first example.

```python
bank = MllamaImageCache(
    model, max_bytes=128 << 10, max_prepared_image_bytes=32 << 10,
    max_namespace_prepared_image_bytes=16 << 10,
)
x, y, z = bank.prepare_images([a, b, c], namespace="team")
rows = [[[1], y, x, [3], z, [5]], [x, [7], y, [9]], [[6, 8]]]
first, state = bank.prefill(rows, namespace="team")
bank.clear_projections("team")
again, _ = bank.prefill(rows, namespace="team")
torch.testing.assert_close(first, again)
bank.release_image(x, namespace="team")
bank.clear("team")
```

The [snapshot registry](../src/coai/inference/mllama_images.py) checks
the entire batch against both budgets before interpolating any image.
Each handle owns its active tiles, even for identical registrations.
An entry costs `tile count × channels × tile height × tile width × element bytes`.
Both limits count tensor payloads only. Registration is disabled by default.
Insufficient capacity raises `BufferError` and publishes no partial batch.

Use handles only with the issuing cache and trusted namespace. They cannot
be serialized. A caller can edit the original image without changing an
existing registration. To replace the picture, register the new tensor.
Raw and registered CPU images can share a request. Use matching dtypes to
skip repeat hashing. If the first canvas forces a dtype conversion, the
cache hashes the converted tiles to match the normal processor.

- `prepared_image_info()` and `prepared_image_bytes(namespace)` report CPU storage.
- `clear_projections(namespace)` and ordinary weight updates drop projected KV
  independently of the CPU data. Changing the vision configuration revokes
  registrations. `release_image` drops one handle while its projection can
  remain eligible for a content match. `clear(namespace)` clears both stores.
- Pass the same `image_cache=bank, namespace="team"` to `MllamaBatcher.plan`
  and `score`. Planning checks all handles and reads tile counts without
  materializing images. Keep registrations valid until scoring returns.
- `prefill` and cached candidate scoring compute visibility over stored slots
  directly. `prepare` still includes a full grid mask by default for custom
  restrictions. Set `include_cross_attention_mask=False` for direct routing
  when no restrictions are needed.

## Share projected KV across rows

When several questions refer to the same images in one trusted batch,
`MllamaImageCache(model, max_bytes=64 << 20, share_rows=True)` can store
one row of projected K/V. The default remains private. With compact memory,
the [planner](../src/coai/nn/attn/cross/sharing.py) matches each image by
content and occurrence rank. Two copies in one question contribute twice
to the softmax. Two questions can reuse the same copy in different orders.
If the union needs more tiles than the widest private row, the default
fallback keeps independent rows. For compact layouts, set
`indexed_tile_block=1` to [share partial overlaps](mllama_index.md).
Full-grid mode keeps private rows and does not accept indexed storage.

Each row owns its visibility map. Text queries and last routes remain
independent. The underlying expanded tensor is readable in full by a caller
holding the batch. Use this only inside a single trust boundary and treat it
as read-only. `memory.select(indices)` makes writable copies and zeroes
unmapped slots. Clearing the projection store leaves issued memory usable.

```sh
python examples/mllama_shared_rows.py
coai-bench image-sharing --device cuda --tile-size 112 --patch-size 7 --tokens 128 --repeats 5
```

The CPU default needs no downloaded weights. The benchmark checks the
boundary and four continuation logits against full-sequence predictions
from raw pixels, then times warm prefill with registered images. On one
RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121 and a small random FP32 model,
five mixed rows produced the following results.

| Layout | Logical image KV | Image KV backing storage | Incremental peak | Median warm prefill |
| --- | ---: | ---: | ---: | ---: |
| Private | 1,973,760 B | 1,973,760 B | 9,843,712 B | 98.62 ms |
| Shared | 1,973,760 B | 394,752 B | 6,685,696 B | 99.38 ms |

`memory.kv_bytes` counts logical entries for existing budget calculations.
`memory.storage_bytes` counts each K/V backing allocation once. Both exclude
routing metadata, the projection store and temporary buffers. The 80% drop
in backing storage applies to this five-row batch. The observed peak fell
by 32%. Five timings on a synthetic workload cannot establish a speedup.

## Reproduce the experiment

```sh
python examples/mllama_image_reuse.py
coai-bench image-reuse --device cuda --tokens 64 --warmup 2 --repeats 7
coai-bench image-reuse --device cuda --tokens 2048 --warmup 2 --repeats 7
```

The target batch above contains five image occurrences and three unique
images. The raw path has nine rectangular image slots. The empty store
merges two repeated occurrences. The partial store already holds A and B.
The warm store holds all three. Each timed trial restores these starting
conditions before synchronization. Forward hooks count real images separately
from padded slots outside timing. The checks compare live visual KV, text KV,
boundary logits and continuation logits against independent computations.

Median milliseconds on one RTX 3060 Laptop GPU, a random tiny model, strict
FP32, query chunks of 128 and one CPU thread. Suffix means a batched,
teacher-forced continuation. Total is measured separately, including CPU
processing, transfers, prefill and that continuation. Raw samples are in
the [64-token](benchmarks/mllama-image-reuse-64-3060.json) and
[2,048-token](benchmarks/mllama-image-reuse-2048-3060.json) reports.

| Suffix tokens | Starting state | Images encoded | Prefill | Suffix | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Raw pixels | 5 | 42.15 | 20.22 | 62.47 |
| 64 | Empty | 3 | 44.20 | 18.15 | 67.66 |
| 64 | Partial | 1 | 47.34 | 20.59 | 70.18 |
| 64 | Warm | 0 | 36.01 | 25.18 | 49.71 |
| 2,048 | Raw pixels | 5 | 39.29 | 88.44 | 127.61 |
| 2,048 | Empty | 3 | 53.36 | 88.65 | 143.56 |
| 2,048 | Partial | 1 | 53.19 | 92.91 | 143.55 |
| 2,048 | Warm | 0 | 33.18 | 89.49 | 135.97 |

The warm store eliminated all vision calls and retained 43,520 bytes.
The largest absolute difference among the recorded checks was below
`5.4e-7`. Strict FP32 matters here because cuDNN may dispatch different
convolution algorithms for singleton and rectangular image batches.
The benchmark restores the caller's precision settings when it returns.

Partial hits saved encoder work but cost more time on this tiny model.
The warm prefill was faster at both lengths. For the long continuation
the warm total was slower in this run. Decoder attention still reads
the same image and text columns. Recheck latency with actual weights,
image sizes and request distributions before provisioning a cache.
