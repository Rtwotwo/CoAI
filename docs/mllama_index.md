# Indexed visual KV for partial image overlap

[Example](../examples/mllama_index.py) · [Cross-attention](../src/coai/nn/attn/cross/indexed.py) · [Memory layout](../src/coai/models/vlm/mllama/memory.py) · [Harness](../src/coai/harness/vlm/image_index.py) · [Measurements](benchmarks/mllama-index-3060.json)

A single gallery can serve questions about different image pairs. Consider
one tile each for images A, B and C. The widest query below uses two tiles.
The union needs three, so [row broadcasting](mllama_image_reuse.md#share-projected-kv-across-rows)
alone would fall back to private rows. An indexed bank stores A, B and C
once and keeps each question's own order.

| Input | Logical addresses | Visible images after the question |
| --- | --- | --- |
| A, B, question | `[0, 1]` | A and B |
| C, text, A, question | `[2, 0]` | A |
| B, B, question | `[1, 1]` | Both occurrences of B |
| Text only | `[-1, -1]` | None |

## Choose a layout

```python
from coai.inference import MllamaImageCache

bank = MllamaImageCache(
    model.eval(),
    max_bytes=64 << 20,
    share_rows=True,
    indexed_tile_block=2,
)
logits, state = bank.prefill(rows, namespace="gallery")
memory = state.memory
if memory is not None:
    print(memory.storage_bytes, memory.kv_bytes)
    if memory.tile_index is not None:
        print(memory.tile_index.nbytes)
```

- Defaults keep independent rows. The existing `share_rows=True` option
  broadcasts a common row when its width fits. Combining both options
  gives this fast path priority.
- `indexed_tile_block=N` alone requests indexed storage for every visual
  batch. It requires `compact_memory=True`. Use a positive integer N to
  bound how many logical tiles are gathered per attention block.
- A block spanning the logical width gathers one private layer and runs
  the ordinary attention backend. Requesting detailed attention weights
  also materializes that layer. Otherwise the streaming implementation
  combines blocks without constructing a full private bank.
- Use one trust domain per batch and namespace. The bank is read-only by
  convention. A caller with direct access to the tensors can read every
  image. `state.select(rows)` creates independent writable copies of the
  chosen rows, including any repeated markers, and zeros padding.
- The cache is intended for evaluation. Supply pixels for vision training.
  The standalone operator supports gradients and has a dense FP64 oracle.
  Its inference memory bound excludes activations retained for backward.

For text continuation, `state.compact_for_decode()` can discard image tiles
that no answer token can read. See [decode measurements](mllama_decode.md)
for layouts that retain an index or switch to a broadcast row.

## Storage and attention

A cross layer stores tensors shaped `[1, kv_heads, bank_tiles * patches, head_dim]`.
A single int64 address table serves all cross layers. The other table,
`slot_ids`, maps logical positions to the original per-row image grid.
Explicit visibility can hide one copy of an image while keeping another
visible. Text before the first image has zero visual update.

Group query heads by their KV head. Each block produces logits over its
own visible occurrences. With previous maximum `m`, mass `l` and weighted
value sum `a`, set `m_new` to the larger of `m` and the current maximum.
Scale both accumulators by `exp(m - m_new)` before adding the new terms.
Use a finite shift for an empty history while preserving its maximum of
negative infinity. The final output is `a / l` for positive mass and zero
otherwise. This preserves the global softmax when the first visible key
arrives after several fully masked blocks.

The [Mllama layout](https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py),
[vLLM block tables](https://docs.vllm.ai/en/stable/design/paged_attention/),
[online normalization](https://arxiv.org/abs/1805.02867) and
[FlashInfer attention states](https://docs.flashinfer.ai/tutorials/recursive_attention.html)
informed this implementation. CoAI maps image occurrences to a request-local
bank using native PyTorch. This path requires no external attention runtime.

## Reproduce the measurement

```sh
python examples/mllama_index.py
coai-bench image-index --device cuda --tile-size 112 --patch-size 7 --tokens 128 --blocks 1 2 5 --warmup 2 --repeats 7
```

The replay uses seven prompts, three four-token answers each and five
distinct images. One image spans two tiles. Nonzero visual gates make
routing observable. The harness checks prefill, two incremental appends
and all candidate logits against independent raw-pixel forward passes.
It measures warm prefill separately from branch scoring. Registration,
image encoding and retained cache payload are outside the timed region.
Peak values are additional CUDA allocations during the measured operation.

On an RTX 3060 Laptop GPU, PyTorch 2.5.1+cu121, synthetic FP32 weights
and 128 question tokens, 35 logical tile slots occupied 4,605,440 KV bytes.
With indexing, six physical tiles occupied 789,504 bytes plus 280 bytes
of addresses. Other routing and text KV tensors are separate. The largest
observed absolute error was below `2.7e-7`.

| Layout | Prefill peak bytes | Median prefill | Branch peak bytes | Median branch scoring |
| --- | ---: | ---: | ---: | ---: |
| Private fallback | 23,080,448 | 39.67 ms | 4,860,928 | 31.91 ms |
| One tile | 7,482,368 | 80.45 ms | 1,066,496 | 73.53 ms |
| Two tiles | 11,858,944 | 78.67 ms | 1,874,944 | 52.56 ms |
| Five tiles, full layer | 18,247,680 | 60.35 ms | 5,920,768 | 34.80 ms |

One-tile blocks minimized the measured peak and added execution time.
Gathering a full layer increased branch peak relative to private rows.
Measure both phases on the target workload before selecting a layout.
`MllamaBatcher.max_kv_bytes` continues to cap logical prompt KV, so enabling
indexing cannot silently increase admitted batch sizes. The persistent
projection LRU is billed independently of issued prompt snapshots.
