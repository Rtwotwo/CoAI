# Shared prompt pages for image-to-text serving

Use this policy when several requests present the same image and question
or differ only in the final text. Each request retains its own generation
limit, stop tokens and cancellation history. The default scheduler still
uses private slots.

## Start on CPU

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
engine = ContinuousBatcher(
    model, ContinuousLimits(2 << 20, resident_bytes=1 << 20, max_active=2),
    decode_backend="paged", page_size=8, share_prefix_pages=True,
)
image = torch.zeros(3, 16, 32)
for name in ("one", "two"):
    engine.submit(name, [image, [33, 34] * 12], namespace="session-1",
                  max_new_tokens=5, stop_token_ids=())
first = engine.step()
assert first[1].matched_tokens == first[0].prompt_tokens
pages = engine.page_info()
assert pages.cold_forwards == 1 and pages.borrowed_pages > 0
assert engine.cancel("one")
while not engine.idle:
    for event in engine.step():
        assert event.request_id == "two"
engine.clear_namespace("session-1")
assert engine.info().resident_bytes == 0
```

This uses a random model and processor-ready CPU input. Load a local
checkpoint with `AutoModelForImageTextToText.from_pretrained(path)` for
real predictions. Follow its tokenizer and image normalization rules.
To use the [CUDA kernel](paged_continuous.md), move the model to CUDA
before constructing the engine and select `decode_backend="paged_cuda"`.
Use one owner, one device and one stream, evaluation mode, greedy selection
and no autocast. The [example](../examples/shared_pages.py) includes an
edited suffix and a late arrival.

## Reuse and isolation

1. Supply a trusted session or tenant namespace. Queued prompts own copies
   of CPU inputs. Matching a live plan uses digests of all processed tensors,
   including names, shapes, dtypes, masks, layout and pixel bytes. Reusing a
   plan still requires checking the page table at admission.
2. Each page depends on its ancestors and the native media or text blocks it
   intersects. Full prompt pages allow multiple readers. The partial final
   page needs one private writer per request. Readers copy its prompt portion
   if it is busy or take ownership if it is idle. Generated columns never
   enter the index.
3. An exact hit also reuses the first greedy token and log probability. A
   partial hit normally restores a contiguous prefix at a native boundary.
   Enable [direct suffix attention](paged_suffix.md) to read matched pages
   in place during the remaining forward pass. A changed block can
   invalidate a preceding partial page. Independent cold rows prefill
   one at a time by default. Enable [batched shared prefill](shared_prefill.md)
   to combine independent misses within the same physical token budget.
4. On cancellation, only the departing lease is released. On admission
   failure, consume `AdmissionError.events` once and retry or cancel queued
   requests. Unpublished leases are discarded. Idle entries can be evicted
   during a failed attempt. Call `clear_namespace` to retire queued and live
   work and evict idle entries for that namespace. This releases ownership
   without zeroing device memory. Call `reset()` after changing weights or
   precision. It abandons all work and clears the index and counters.

## Budget and instrumentation

With sharing enabled, `max_kv_bytes` sets a single fixed pool, rounded down
to whole pages. `resident_bytes` limits idle reuse **inside** it. Zero
disables idle retention while still allowing simultaneous readers.
The page size also sets the native text block size. The private store's
`block_size` option has no effect here.

Each row reserves its rounded prompt and decode horizon at admission.
Complete shared pages count once. Inactive pages can be evicted to admit
live rows. The FIFO prefill token limit counts full prompt lengths even
on hits. Inspect `last_step.prefill_tokens` for actual forward work.

- `pool_bytes` counts fixed KV storage. Weights, processor tensors, temporary
  prefix restores, activations and runtime workspaces require extra memory.
- `info().active_kv_bytes` counts unique reserved live pages. Add
  `info().resident_bytes` for idle occupancy. Neither measures peak VRAM.
- `page_info().borrowed_pages` is the number of avoided live reservations.
  `logical_pages` equals active plus borrowed pages. Work counters include
  attempts before a failed admission. Completed request totals are separate.

## Reproduce the paired comparison

```console
python examples/shared_pages.py
coai-bench shared-pages --family llama4 --device cuda --length 512 --requests 4 --steps 5 --page-size 16 --repeats 3 --output paired.json
```

The [raw traces](benchmarks/shared-pages-3060.json) use random FP32 models
on an RTX 3060 Laptop GPU. Both policies reserve the same pool and keep
zero idle pages. Four identical requests arrive together. One is cancelled
after its first token and a replacement joins while the others are live.
Each surviving request emits six tokens. Timing includes submission,
cancellation and replacement. Pool construction and warm-up are excluded.
The harness alternates policy order, synchronizes at the first and final
step and reports medians over three runs. First-step time covers all four
initial submissions. Each question has 512 tokens before image expansion.

| Family | Active private KiB | Active shared KiB | First private ms | First shared ms | Total private ms | Total shared ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 2112 | 576 | 31.75 | 34.46 | 114.19 | 96.57 |
| `internvl` | 2112 | 576 | 22.41 | 25.65 | 87.68 | 73.40 |
| `llama4` | 1088 | 296 | 42.57 | 47.60 | 187.36 | 152.76 |
| `llava` | 544 | 148 | 20.20 | 26.29 | 78.02 | 70.26 |
| `llava_next` | 576 | 156 | 49.16 | 38.92 | 130.87 | 102.25 |
| `ministral3_vl` | 1056 | 288 | 36.52 | 37.00 | 126.22 | 97.70 |
| `mistral3` | 1056 | 288 | 39.61 | 31.87 | 125.68 | 89.86 |
| `qwen2_5_vl` | 1056 | 288 | 38.04 | 35.02 | 127.09 | 91.79 |
| `qwen3_vl` | 1584 | 432 | 37.70 | 33.01 | 131.10 | 105.04 |
| `smolvlm` | 1056 | 288 | 35.01 | 37.84 | 116.52 | 99.68 |

All token sequences agreed. Maximum absolute log probability difference
was below 4.8e-7. The median reduction across the ten total times was
19.2%. Six families took longer to deliver the first step. The synthetic
duplicate workload favors reuse. Measure the actual request distribution
and arrival rate before choosing a policy.

## Sources and implementation

- [PagedAttention](https://arxiv.org/abs/2309.06180) and
  [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- [SGLang](https://arxiv.org/abs/2312.07104)
- [Page ownership](../src/coai/generation/shared_pages.py),
  [read-only checks](../src/coai/ops/attn/paged_step.py) and
  [paired replay](../src/coai/harness/kv/shared_pages.py)
