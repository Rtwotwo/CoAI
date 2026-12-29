# Scheduling variable-length visual prompts

[Runner](../src/coai/harness/kv/prefill.py) · [Planner](../src/coai/harness/kv/prefill_plan.py) · [Cache traversal](../src/coai/generation/prefix/batch.py) · [Example](../examples/prefill.py) · [Regression tests](../tests/harness/test_prefill_runner.py)

Use one `PrefillRunner` for an offline burst of image and text questions.
It issues a first greedy text token per row and can pass the unpadded KV
to a decoder, reranker or caller-owned session. A second burst can reuse
the same content under the same application-authorized namespace.

For LLaVA, LLaVA-NeXT and LLaVA-NeXT-Video, use
[retained batches](llava_batches.md) when every group needs to keep its
KV for subsequent decoding under one shared allowance. This path also
supports paused requests, reordered branches and removal of masked slots.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness import PrefillLimits, PrefillRunner

config = AutoConfig.for_model("llama4")
model = AutoModelForImageTextToText.from_config(config).eval()
runner = PrefillRunner(model, PrefillLimits(2 << 20, max_batch_size=4),
                       resident_bytes=1 << 20, max_forward_tokens=160)
image = torch.rand(3, 16, 32)
rows = [[image, [30, 31]], [[32] * 90], [image, [30, 35]]]
first = runner.run(rows, namespace="session")
again = runner.run(rows, namespace="session")
assert first.first_tokens == again.first_tokens
assert all(row.matched == row.length for row in again.requests)
print(again.first_tokens, [group.rows for group in again.groups])
```

For a local CoAI checkpoint, construct the model with
`AutoModelForImageTextToText.from_pretrained(directory).eval()`. Keep it on
one device at native precision. Use `coai.harness.PREFILL_FAMILIES` for
the supported model types. Requests contain CPU CHW images interleaved
with ordinary token lists. A text-only row is valid. The native processor
determines image geometry and normalization. For example, LLaVA expects
the configured CLIP resolution for normalized floats, Qwen images must fit
the patch grid, and Idefics3 and SmolVLM take normalized floating inputs.
Video and physically truncated sliding windows require other paths.

The optional `consume(index, logits, cache)` callback sees a borrowed
single row before the runner advances to the next batch. The [example](../examples/prefill.py)
decodes two additional words and places them in their original input
order. Keep the callback synchronous. To retain a private copy, use
`cache.select(torch.tensor([0], device=logits.device))` and clone logits.
Charge retained rows to your own memory budget. A callback failure stops
the burst and leaves completed deliveries and valid resident KV intact.

## What each limit controls

* `max_kv_bytes` covers one issued rectangular KV plus the reserved resident
  trie. The persistent reservation includes each saved boundary state.
  A row costs `2 * layers * kv_heads * head_dim * bytes_per_element` per
  physical token. The planner charges every padded slot. A singleton
  that cannot fit fails before any decoder call or callback.
* `resident_bytes=0` uses direct batched model prefill. A positive value
  reserves persistent capacity even while empty. This keeps admission
  independent of LRU order. Use `runner.clear(namespace=...)` at session
  expiry and clear the entire runner after untracked adapter changes.
* `max_padded_tokens` limits the rectangle independently of bytes.
  `max_forward_tokens` can limit a collective decoder call without
  shrinking the issued rectangle. An oversized cold group takes the
  row-by-row route. A hot group still restores its spans in one allocation.
  With no resident store the planner caps the rectangle instead.
* Model weights, host-side encoded rows, temporary projections, logits,
  cache metadata, in-flight decoder scratch, callbacks and allocator
  reserves need separate capacity. A KV budget cannot enforce a device
  memory ceiling. For long-lived processes also [reuse streams](prefix_streams.md#keep-worker-memory-bounded).

All rows arrive together. CPU processing runs once per row in a burst,
before scheduling. Each group includes the oldest pending row. The
planner examines at most `lookahead` rows and favors smaller increases in
padding. A pending row can be overtaken by at most `max_bypass` younger
rows. Set zero for contiguous arrival order. Row delivery can be
out of order, while the report always follows the input.

## Batch semantics

Every row is padded on the right. This preserves the singleton physical
columns used by [Llama 4](llama4.md). The callback removes the tail before
continuation and retains the underlying rotary cursor, including compressed
MRoPE coordinates. Native processors keep tile order, per-image masks
and true pixel sizes through reordering.

The [content-aware prefix tree](https://docs.vllm.ai/en/latest/design/prefix_caching/)
and [radix cache](https://arxiv.org/abs/2312.07104) motivate the shared
storage. CoAI schedules and materializes the following paths.

| Trace | Decoder work |
| --- | --- |
| direct | Native forward without cross-request residency |
| serial | Original per-row trie traversal with `batch_dense=False` |
| cold_batch | One forward for previously unseen roots, then shared edge insertion |
| marker_replay | Recompute at most two opening tokens before a distinct image to keep the batch together |
| resident_batch | Copy matching spans into the final tensor and apply the language head |
| mixed_batch | Read complete rows and compute missing suffixes in lookup order |
| bounded_batch | Limit cold or mixed forward work to one row at a time |
| precision_batch | Preserve singleton KV accuracy for CUDA BF16 Llama 4 |

On the RTX 3060, a four-row Llama 4 CUDA BF16 run with different image
tile counts exceeded the per-layer key tolerance at layer index 2. The
runner schedules individual forwards for this combination. A resident
store still issues one packed batch and can read complete hits together.
With zero residency the runner admits one row per group. Other models
and precisions keep their regular policy.

Only already computed, actually reused tokens appear in `matched`. This
excludes marker replays and shared edges discovered after a collective
forward. Mixed batches resolve parents immediately before use so an
earlier eviction cannot invalidate a later lookup. Each runner rejects
concurrent entries. Coordinate weight changes and device transfers between
bursts. CPU inputs and a finite queue are required.

## Reproduce the measurement

```sh
coai-bench prefill --family llama4 --device cuda --repeats 3
coai-bench prefill --family llama4 --device cuda --repeats 3 --max-forward-tokens 160
```

The [ten-family run](benchmarks/prefill-3060.json) used PyTorch 2.5.1+cu121,
an RTX 3060 Laptop GPU, FP32 tiny local random weights, eight prompts, at
most four rows per group, and a 2 MiB KV limit including 1 MiB of resident
capacity. Each policy completed one audited cold burst and one replay
before three timed pairs in rotating order. The audit compared every
visible layer, cursor, first-token logits and two appended tokens to
independent singletons. The largest absolute difference was 3.06e-6.

The table shows median wall milliseconds for the complete burst. FIFO
uses contiguous arrival order and individual cache construction. Batched
uses bounded reordering and collective prefill. The JSON also includes a
length-aware serial control. Smaller values are faster.

| Family | Cold FIFO | Cold batched | Replay FIFO | Replay batched |
| --- | ---: | ---: | ---: | ---: |
| llama4 | 489.40 | 153.82 | 40.32 | 35.42 |
| llava | 188.29 | 67.85 | 30.65 | 24.18 |
| llava_next | 223.24 | 79.67 | 35.38 | 30.70 |
| internvl | 177.65 | 65.72 | 33.91 | 29.04 |
| smolvlm | 172.56 | 63.94 | 28.12 | 26.26 |
| idefics3 | 172.29 | 68.54 | 28.52 | 28.87 |
| mistral3 | 166.98 | 71.78 | 35.53 | 17.39 |
| ministral3_vl | 202.82 | 83.45 | 33.26 | 25.99 |
| qwen2_5_vl | 171.33 | 82.57 | 32.35 | 26.50 |
| qwen3_vl | 212.00 | 89.96 | 28.87 | 24.50 |

Llama 4 used 560 padded positions across the burst versus 864 with FIFO.
Replay peak incremental allocation fell from 392,192 to 257,536 bytes.
Cold peak allocation rose from 1,360,384 to 3,188,736 bytes. A [separate
run with a 160-position ceiling](benchmarks/prefill-bounded-3060.json)
kept the 116-slot forward together and serialized the 444-slot group.
The peak fell to 1,517,568 bytes and cold latency rose to 296.45 ms.
Measure on target shapes before choosing limits.

`encode_ms` covers entry checks and processor work. `plan_ms` covers host
admission. Each request's `wait_ms` starts at burst arrival and includes
both stages plus service of preceding groups. `ready_ms` includes collation,
device transfer, cache work and first-token selection. The peak belongs to
the entire group and is repeated for its rows. Never sum these row peaks.
`measure_peak=True` resets process-wide PyTorch device peak counters.
Reported increments are relative to each pre-group live allocation.
These results describe burst execution with synthetic inputs. They do
not establish full-checkpoint memory usage or online service throughput.
