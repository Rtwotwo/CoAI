# Compact visual KV for Mllama text continuation

[Example](../examples/mllama_decode.py) · [Planner](../src/coai/nn/attn/cross/compaction.py) · [Cache](../src/coai/models/vlm/mllama/memory.py) · [Harness](../src/coai/harness/vlm/image_decode.py)

A prompt can refer to many images even when the final answer can directly
attend to only one. Finish prefill with the original images, then retain
the visual columns reachable from the final valid token. The text cache
still contains information from earlier parts of the conversation.

## Use the cache

```python
from coai.inference import MllamaImageCache

bank = MllamaImageCache(model.eval(), max_bytes=64 << 20, indexed_tile_block=2)
logits, state = bank.prefill(rows, namespace="gallery", compact_decode=True)
token = logits.argmax(-1, keepdim=True)
scores, advanced = model.decode(token, state)
assert advanced.memory is state.memory
```

Use `model.prefill(**prompt, compact_decode=True)` with pixels, a full
visual memory or a custom cross-attention mask. `model.generate` and
`MllamaBatcher.score` accept the same keyword. The default is `False`.
For a prefix already in memory, call `state.compact_for_decode()`.

- The first prediction always uses the original prompt. The copy happens
  once before appending more text. Calling the method again on the result
  returns the same snapshot.
- Reuse the original visual memory or the projection cache for another
  question. A reduced memory rejects fresh prompts, including after a
  writable `select` fork. A cached continuation cannot replace its image
  group. This optimization depends on that contract.
- Both snapshots share immutable text KV, positions and padding metadata.
  The reduced visual tensors own their storage. Release references to the
  full visual memory to reclaim its bytes. The projection LRU has a separate
  budget. The batch planner continues to reserve the full prompt payload.
- The planner synchronizes once to size the output. Indexed planning copies
  a small masked address table to the host. Keep compaction outside CUDA
  graph capture and outside the per-token loop.
- Use a single trust boundary for a shared batch. Read-only shared tensors
  contain other rows' tiles. `select` returns private copies and clears
  inaccessible columns.

## Which tiles survive?

The [Mllama interface](https://huggingface.co/docs/transformers/en/model_doc/mllama)
defines per-token image and tile visibility. The
[Transformers 4.57.3 generation implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py)
repeats the final mask for generated tokens. CoAI records the final **valid**
position of each row, including for right-padded prompts. It uses this
recorded mask after caller restrictions. Reconstructing the group from
image markers alone would lose tile-level restrictions.

| Source | Retained representation |
| --- | --- |
| Private or full grid | Gather each row in its original order and pad to the largest live count. |
| Broadcast | Keep the union of live columns and preserve the zero batch stride. Short rows retain holes in their routes. |
| Indexed | Keep each surviving bank address once. Broadcast if a widest row has no duplicate address and every other live row is a subsequence of it. Otherwise remap the index in logical order. |
| No visible tiles anywhere | Discard all visual KV and skip the gated cross layers. |

The [indexed path](mllama_index.md) retains repeated addresses as distinct
logical occurrences. This preserves the softmax denominator. For example,
a row that ends with B, C, B still has three visible positions even when its
bank has just two unique images. The same plan applies to every K and V
projection. A new width may change diagnostic attention shapes.

## Reproduce the replay

```sh
python examples/mllama_decode.py
coai-bench image-decode --device cuda --scenario overlap --tile-size 112 --patch-size 7 --tokens 64 --steps 8 --block 2 --warmup 2 --repeats 7
coai-bench image-decode --device cuda --scenario mixed --tile-size 112 --patch-size 7 --tokens 64 --steps 8 --block 2 --warmup 2 --repeats 7
```

The replay uses a small random FP32 model with nonzero visual gates,
five prompts including one text-only row, and three answers of eight
tokens each. The reference recomputes each complete sequence from pixels.
The harness checks the boundary, every single-token append and all
candidate logits before alternating the measurement order. Timings below
are medians on one RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121.

### Overlap [raw data](benchmarks/mllama-decode-overlap-3060.json)

| Layout before → after | KV bytes | One-time ms | Eight steps ms | Decode peak bytes | Three branches ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| private → private | 4,605,440 → 1,973,760 | 1.58 | 126.32 → 112.46 | 5,208,576 → 2,525,696 | 18.18 → 18.47 |
| broadcast → broadcast | 921,088 → 394,752 | 1.04 | 140.45 → 119.04 | 1,524,224 → 946,688 | 20.23 → 20.58 |
| indexed → broadcast | 921,088 → 394,752 | 1.05 | 211.35 → 123.62 | 1,222,144 → 946,688 | 38.14 → 30.31 |

### Mixed [raw data](benchmarks/mllama-decode-mixed-3060.json)

| Layout before → after | KV bytes | One-time ms | Eight steps ms | Decode peak bytes | Three branches ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| private → private | 4,605,440 → 1,973,760 | 3.31 | 162.33 → 193.68 | 5,208,576 → 2,525,696 | 20.56 → 19.99 |
| broadcast → broadcast | 921,088 → 789,504 | 1.25 | 125.25 → 120.52 | 1,524,224 → 1,379,840 | 23.46 → 30.12 |
| indexed → indexed | 921,088 → 789,504 | 1.05 | 216.19 → 159.96 | 1,222,144 → 1,222,144 | 27.02 → 26.49 |

The one-time column measures the copy with the original snapshot still
live. Eight-step times exclude that copy, prefill, token sampling and
vision encoding. KV storage counts backing K/V allocations, excluding
text KV and routing metadata. Decode peaks are extra CUDA allocations
above the live baseline. They include workspaces and the growing text KV.

In the overlap case an indexed bank became a broadcast row. In the mixed
case six of seven bank tiles remained reachable across the batch. A
private mixed batch saved space but took longer to decode in this run.
The replay uses synthetic data. Recheck latency and one-time cost with
your own image groups, model size and continuation lengths.

## Regression checks

```sh
python -m pytest -q tests/nn/test_decode_tiles.py tests/inference/test_mllama_decode.py
python -m pytest -q tests/reference/test_mllama_parity.py
```

The planner tests cover every mask on two rows of three columns for all
three input layouts. Integration tests cover repeated images, per-tile
restrictions, padding, writable forks, stale weights and empty visual
states. The optional upstream check uses identical tiny weights and
independent full sequences in Transformers 4.57.3.
