# Video prefix eviction under memory pressure

For decoders with recurrent layers, use the separate
[hybrid checkpoint comparison](hybrid_pressure.md). It reports the
difference between a matching prefix and a restorable state.

A user can continue a video answer even after another request has evicted
the original shared prefix. The decoder owns a private working snapshot.
The shared store controls what a later request can reuse.

[Run the example](../examples/prefix_pressure.py) or
[inspect the policy implementation](../src/coai/generation/prefix/eviction.py).
The example sizes the cache for one prompt, forces its eviction with an
identical request in another namespace, forks the first answer and checks
both continuations against fresh unpadded forwards.

```bash
python examples/prefix_pressure.py
coai-bench prefix-pressure --family llava_next_video --budget-percent 150
coai-bench prefix-pressure --family qwen2_5_vl --namespace-percent 50 --feature-percent 0
coai-bench prefix-pressure --family qwen3_vl --budget-percent 75 150 250
```

## Choose a policy

Pass a policy to [MultimodalPrefixCache](../src/coai/generation/prefix/store.py).
Its scope is the shared decoder tree. The projection and tile caches
keep independent recency lists. No change to weights, checkpoints or
model construction is required.

```python
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
store = MultimodalPrefixCache(
    model,
    max_bytes=4 << 20,
    max_namespace_bytes=2 << 20,
    max_feature_bytes=1 << 20,
    block_size=16,
    video_granularity="group",
    eviction_policy="tlru",
    tail_threshold_tokens=80,
    next_prompt_tokens=8,
)
engine = QwenVLBatcher(model, max_kv_bytes=8 << 20, prefix_cache=store)
batch = engine.prefill([[[32, 33, 34]]], namespace="private-session")
print(store.eviction_policy, store.info().tensor_bytes, batch.visible_lengths)
```

Only choose the two tail parameters for `tlru`. To use another policy
remove both and set `eviction_policy` to one of the other values.

| Name | Next eligible victim | Queue maintenance |
| --- | --- | --- |
| `lru` | Least recently touched leaf. This remains the default. | Constant time |
| `fifo` | Oldest insertion, even after a hit | Logarithmic |
| `lfu` | Fewest repeated visits, then earliest access | Logarithmic |
| `tlru` | A leaf whose removal preserves the expected prefix, then the oldest access | Logarithmic |

A node with children cannot be evicted. The incoming parent is pinned
while the new boundary is installed. A request first satisfies its
namespace ceiling, then the global byte limit. Both queues rank the same
candidates using one logical clock. Per-namespace caps are ceilings,
so a quiet namespace has no reserved minimum. The caller chooses a
private namespace for each isolation boundary.

FIFO, LFU and T-LRU keep one indexed heap entry per eligible leaf at each
applicable level. Updates overwrite the previous rank. The last child
leaving a branch can expose a parent with an earlier timestamp. LFU and
T-LRU remember visits to shared interior edges. Each matched row counts
once per edge, including a match discovered while publishing a collective
batch. Initial creation counts as zero reuses. LFU counts have no aging
and reset on eviction. Counters measure logical matches even if a cold
collective batch computed overlapping inputs together.

### How the tail threshold works

Let H be the longest fused history seen through a resident edge, Q the
estimated number of new prompt tokens and T the acceptable recomputation
in tokens. The retained prefix target is `max(0, H + Q - T)`. Classify a
leaf as eligible for early removal if the parent alone covers that many
tokens. Prefer those leaves first. Within either class choose the oldest
access, breaking ties by creation order.

For a 12-token history with Q = 2 and T = 6, the target is eight tokens.
With edges ending at eight and twelve, the final four tokens can go first.
The remaining edge still remembers a depth of twelve. Trimming does not
move the target toward zero. A shorter later request cannot erase that
high-water mark. A shared ancestor conservatively tracks the longest
observed continuation. An indivisible media block may straddle the target.

CoAI applies this rule to prefill input history, including prior answers
only when the caller submits them in a later prompt. The store does not
observe private decode operations. The input path stays pinned and
fallback eviction can cross the target, so this is a ranking rule without
a latency guarantee. Active batch sizes, rotary positions and resident
payload bytes are separate quantities.

The policy follows the two-stage reasoning of
[Tail-Optimized LRU](https://arxiv.org/abs/2510.15152) and the
[SGLang eviction strategies](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/evict_policy.py).
The [RadixAttention paper](https://arxiv.org/abs/2312.07104) describes
sharing tree prefixes. CoAI uses its own physical edges, namespace
ceilings and indexed queues. The pressure test uses a token proxy and
does not reproduce a serving latency distribution from the paper.

## What the replay measures

The [harness](../src/coai/harness/kv/prefix_pressure.py) sends twelve turns
from three namespaces. Each turn includes a mixed image/video request
and a short text neighbor. The sequence contains an exact replay, an
eight-token extension, a changed frame and a new leading question token.
The same input appears under different namespaces. The audit rejects
cross-namespace hits even if they return identical scores.

One hundred percent is the measured charge of the original two requests
in an empty store. It includes boundary summaries and all fused media
slots. The feature cache has a separate percentage of its own original
charge. A namespace cap applies to decoder bytes only. Each active
snapshot is budgeted separately. These are tensor payload limits.
Allow additional space for metadata, model weights, live branches,
reference histories, activations and compaction.

For each policy the audit compares scores, cursors, masks and every valid
layer K and V to independent eager singleton histories. It retains the
first issued batch until the final turn, forks it and checks two different
video continuations and a resumed text lane. The counter on the vision
encoder measures pre-merge patches, even with feature caching disabled.
LLaVA counts spatial patches over individual tiles and frames. Qwen
counts packed spatiotemporal patch rows. Compare policies within one
family. The three models have different visual tokenization and widths.

## GPU results

Three independent processes ran on an RTX 3060 Laptop GPU with
PyTorch 2.5.1+cu121, FP32, one host thread, seed 711 and random tiny
models. The length argument is 256. LLaVA also appends a fixed token
before the first image. All policies use coalesced decoder storage, a
16-token text block, 100% feature capacity, a next-turn estimate of
eight tokens and an excess threshold of 80. Only T-LRU consumes the
estimate and threshold during eviction.

Each case runs an untimed audit and four timed replays with an empty
store at the start of each replay. Order rotates so every policy appears
once at each position. Each measured turn synchronizes before and after
prefill. The time column is the median of the four sums of twelve prefill
times. It includes transfers, lookup, projection, insertion and restoration.
It excludes host preparation, calibration, oracle checks and answer decoding.
The independent reference uses quadratic attention. Reduce length on
memory-constrained devices.

- **Computed** sums uncached decoder tokens across all rows including cold starts.
- **Excess** sums `max(0, uncached_tokens - 80)` per row.
- **Patches** counts actual vision encoder input during the audit.
- **ms** reports synchronized trace time. It includes no network or queue delays.

| Model | KV capacity | Policy | Computed | Excess | Patches | ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| LLaVA-NeXT-Video | 75% | LRU | 3343 | 2356 | 1328 | 312.24 |
| LLaVA-NeXT-Video | 75% | FIFO | 3343 | 2356 | 1328 | 307.34 |
| LLaVA-NeXT-Video | 75% | LFU | 3331 | 2356 | 1328 | 286.96 |
| LLaVA-NeXT-Video | 75% | T-LRU | 3343 | 2356 | 1328 | 314.02 |
| LLaVA-NeXT-Video | 150% | LRU | 2596 | 1831 | 1312 | 325.15 |
| LLaVA-NeXT-Video | 150% | FIFO | 2596 | 1831 | 1312 | 325.12 |
| LLaVA-NeXT-Video | 150% | LFU | 2424 | 1671 | 1312 | 309.31 |
| LLaVA-NeXT-Video | 150% | T-LRU | 2604 | 1831 | 1312 | 323.50 |
| LLaVA-NeXT-Video | 250% | LRU | 2019 | 1402 | 1072 | 273.10 |
| LLaVA-NeXT-Video | 250% | FIFO | 2077 | 1530 | 992 | 251.77 |
| LLaVA-NeXT-Video | 250% | LFU | 1739 | 1275 | 800 | 225.57 |
| LLaVA-NeXT-Video | 250% | T-LRU | 2115 | 1530 | 1024 | 270.11 |
| Qwen2.5-VL | 75% | LRU | 2992 | 1996 | 1236 | 325.87 |
| Qwen2.5-VL | 75% | FIFO | 2992 | 1996 | 1236 | 325.34 |
| Qwen2.5-VL | 75% | LFU | 2992 | 1996 | 1236 | 323.06 |
| Qwen2.5-VL | 75% | T-LRU | 2992 | 1996 | 1236 | 331.12 |
| Qwen2.5-VL | 150% | LRU | 2308 | 1537 | 1212 | 326.34 |
| Qwen2.5-VL | 150% | FIFO | 2308 | 1537 | 1212 | 336.68 |
| Qwen2.5-VL | 150% | LFU | 2152 | 1393 | 1212 | 300.89 |
| Qwen2.5-VL | 150% | T-LRU | 2328 | 1537 | 1212 | 329.96 |
| Qwen2.5-VL | 250% | LRU | 1745 | 1142 | 996 | 341.52 |
| Qwen2.5-VL | 250% | FIFO | 1861 | 1302 | 936 | 316.87 |
| Qwen2.5-VL | 250% | LFU | 1561 | 1085 | 756 | 284.06 |
| Qwen2.5-VL | 250% | T-LRU | 1960 | 1302 | 1128 | 368.14 |
| Qwen3-VL | 75% | LRU | 3043 | 2056 | 1236 | 431.98 |
| Qwen3-VL | 75% | FIFO | 3043 | 2056 | 1236 | 429.32 |
| Qwen3-VL | 75% | LFU | 3031 | 2056 | 1236 | 398.55 |
| Qwen3-VL | 75% | T-LRU | 3043 | 2056 | 1236 | 418.35 |
| Qwen3-VL | 150% | LRU | 2387 | 1618 | 1212 | 484.70 |
| Qwen3-VL | 150% | FIFO | 2387 | 1618 | 1212 | 475.76 |
| Qwen3-VL | 150% | LFU | 2231 | 1474 | 1212 | 428.79 |
| Qwen3-VL | 150% | T-LRU | 2395 | 1618 | 1212 | 472.90 |
| Qwen3-VL | 250% | LRU | 1838 | 1244 | 972 | 423.22 |
| Qwen3-VL | 250% | FIFO | 1911 | 1356 | 888 | 376.91 |
| Qwen3-VL | 250% | LFU | 1602 | 1130 | 732 | 342.42 |
| Qwen3-VL | 250% | T-LRU | 2030 | 1356 | 1104 | 435.24 |

At 250%, LFU reduced decoder and visual work relative to LRU on all
three fixtures. A larger cache did not consistently lower the measured
time. For example, Qwen2.5-VL under LRU needed fewer decoder tokens at
250% than at 150%, while elapsed time increased. T-LRU also increased
excess tokens at 250% on this trace. The combination of edits, forced
path insertion, coarse media boundaries and a fixed turn estimate limits
what the ranking can achieve. Use your own workload before changing the
default. These observations cover only the published small-model trace.

### Reproduce the table

```bash
coai-bench prefix-pressure --family llava_next_video --device cuda --length 256 --seed 711 --repeats 4 --budget-percent 75 150 250 --threshold-tokens 80 --output llava.json
coai-bench prefix-pressure --family qwen2_5_vl --device cuda --length 256 --seed 711 --repeats 4 --budget-percent 75 150 250 --threshold-tokens 80 --output q25.json
coai-bench prefix-pressure --family qwen3_vl --device cuda --length 256 --seed 711 --repeats 4 --budget-percent 75 150 250 --threshold-tokens 80 --output q3.json
```

Output files must be new. Raw captures are available for
[LLaVA-NeXT-Video](benchmarks/prefix-pressure-llava-next-video-3060.json),
[Qwen2.5-VL](benchmarks/prefix-pressure-qwen25-3060.json) and
[Qwen3-VL](benchmarks/prefix-pressure-qwen3-3060.json).
The [report tests](../tests/docs/test_prefix_pressure_reports.py) rebuild
all rows from the per-turn records. See also the [Qwen video clocks](qwen_batches.md)
and [LLaVA batch ownership](llava_batches.md).
