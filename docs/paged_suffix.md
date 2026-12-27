# Direct prefix reads for edited image prompts

An image can stay on screen while the user changes a question. With
`direct_suffix=True`, each decoder layer reads the existing KV pages and
the newly projected suffix in one attention pass. The scheduler can also
reuse the beginning of an album when a later image changes.

## Try an edit

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
engine = ContinuousBatcher(
    model, ContinuousLimits(4 << 20, max_active=2),
    decode_backend="paged", page_size=7,
    share_prefix_pages=True, direct_suffix=True,
)
image = torch.rand(3, 16, 32)
for name, question in (("first", [44] * 40), ("edit", [44] * 38 + [51, 52])):
    engine.submit(name, [image, question], namespace="album", max_new_tokens=4, stop_token_ids=())
    events = engine.step()
assert events[-1].matched_tokens > 0
info = engine.page_info()
assert info.partial_hits == info.direct_hits == 1 and info.restored_columns == 0
assert info.direct_columns == events[-1].prompt_tokens - events[-1].matched_tokens
assert engine.cancel("first")
while not engine.idle:
    engine.step()
assert engine.info().active_kv_bytes == 0
```

The example uses random weights and pretokenized inputs. See the
[executable comparison](../examples/paged_suffix.py) for a second image,
cancellation and score checks. For a real deployment use the checkpoint's
processor and model, a trusted per-tenant namespace, and a KV budget based
on its actual layer dimensions. Keep weights and preprocessing fixed for
the lifetime of the engine. Destroy the engine before swapping adapters
or weights. Never assign namespaces directly from untrusted request data.

## Operational contract

- Supported families are Idefics3, InternVL, Llama 4, LLaVA, LLaVA-NeXT,
  Ministral 3 VL, Mistral 3, Qwen2.5-VL, Qwen3-VL and SmolVLM. This path
  serves image and text prompts with greedy text output on one device.
- Use `paged` for the PyTorch implementation. Move the model to an NVIDIA
  GPU and select `paged_cuda` for the NVRTC kernel. CUDA supports FP16,
  BF16 and FP32, head widths up to 256 and fewer than 2³¹ elements per
  KV plane. Use one eager CUDA stream. CUDA graph replay would bypass the
  storage and stream checks. An unsupported launch fails explicitly.
- Both backends require `share_prefix_pages=True`. Pass
  `direct_suffix=False` to a new engine to return to the default contiguous
  restore. [Batched cold prefill](shared_prefill.md) is independent.
  Partial hits run individually unless [packed suffixes](packed_suffix.md)
  are enabled. Exact hits reuse cached next-token
  scores and skip the extension kernel.
- A native text or image boundary can precede the first changed token.
  Budget for the entire unmatched tail. `direct_hits` counts a subset of
  `partial_hits`. `direct_columns` counts new KV positions. On the default
  path `restored_columns` counts copied prefix positions. The fixed page
  pool is unchanged. The suffix projections for all layers, media staging,
  output pages and inference workspace still need memory.
- The scheduler keeps prefix pages live during extension. It publishes
  new pages only after the missing planes have been written. An edit
  after the last image stages only the unmatched token IDs. A media edit
  uses the full input plan and encodes complete new image spans. Shared
  full pages stay immutable when the parent finishes or is cancelled.
  See [pool limits and retention](shared_pages.md).

## Computation

[The model adapter](../src/coai/generation/paged_suffix.py) keeps physical
columns separate from the rotary cursor. It applies Qwen visual positions
and DeepStack residuals at native layer boundaries. Llama 4 uses physical
columns for its chunks. Decoder projections and feed-forward layers use
the model's existing parameters. Only the last hidden state needs logits.

[The operator](../src/coai/kernels/paged_extend.py) streams visible keys
from the page table and then the local suffix into a common FP32 softmax.
The portable path bounds each score tile to 32 queries by 128 keys.
[The CUDA kernel](../src/coai/kernels/cuda/paged_extend.cu) shares KV loads
between adjacent queries and merges per-warp sums after rescaling to a
common maximum. It reads no unused slots from a partial prefix page.
The index applies the same visibility rules to full attention, sliding
windows, absolute chunks and grouped query heads.

Design references include [PagedAttention](https://arxiv.org/abs/2309.06180),
[online softmax](https://arxiv.org/abs/1805.02867),
[FlashInfer page layout](https://docs.flashinfer.ai/tutorials/kv_layout.html)
and [SGLang extend attention](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py).

## Reproduce the measurements

```sh
python examples/paged_suffix.py
coai-bench paged-suffix --family llama4 --repeats 1
coai-bench paged-suffix --family qwen3_vl --device cuda --length 2048 --suffix 13 --images 2 --steps 4 --page-size 16 --repeats 5 --output edit.json
```

The [paired traces](benchmarks/paged-suffix-3060.json) use seeded, small
FP32 models on one RTX 3060 Laptop GPU. Each policy starts with a fresh
pool and a live two-image prompt. The timed region starts at submission
of an edit to the last 13 of 2,048 question tokens. The first step includes
one decode of the parent. Total time includes parent cancellation and
four more child tokens. Each policy warms up once and alternates order
over five repetitions. The harness rejects token or score mismatches.

Times are medians in ms. Peak is the largest first-step increase in
allocated PyTorch memory in KiB above the synchronized live baseline.
This excludes the pool and the model. Allocator reuse and system load
affect these numbers. Repeat on your own checkpoint and traffic mix.

| Family | Restore peak | Direct peak | Restore first | Direct first | Restore total | Direct total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 4880.0 | 133.5 | 59.58 | 44.88 | 115.20 | 101.89 |
| `internvl` | 4925.0 | 1124.0 | 43.16 | 33.01 | 105.64 | 74.99 |
| `llama4` | 5945.5 | 70.0 | 105.61 | 78.72 | 230.07 | 207.98 |
| `llava` | 3241.0 | 58.0 | 41.68 | 32.49 | 82.94 | 74.14 |
| `llava_next` | 5016.5 | 72.0 | 49.41 | 39.90 | 97.97 | 92.92 |
| `ministral3_vl` | 3504.5 | 64.5 | 55.69 | 39.15 | 105.96 | 98.06 |
| `mistral3` | 3504.0 | 64.5 | 47.45 | 36.80 | 97.56 | 83.76 |
| `qwen2_5_vl` | 3752.5 | 1101.5 | 60.29 | 51.69 | 120.99 | 109.76 |
| `qwen3_vl` | 5414.5 | 125.5 | 59.36 | 47.72 | 130.71 | 130.57 |
| `smolvlm` | 3804.0 | 117.5 | 55.13 | 45.29 | 112.41 | 98.12 |
