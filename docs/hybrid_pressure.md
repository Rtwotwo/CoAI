# Retain and fork Qwen3.5 video answers

A text prefix can match the cache while its recurrent state is missing.
In a hybrid decoder, the last restorable checkpoint determines where the
next forward starts. This guide shows how to size a live batch, change a
video timestamp and measure the work of restoring a branch.

[Offline example](../examples/hybrid_pressure.py) ·
[Inference API](../src/coai/inference/qwen.py) ·
[Replay harness](../src/coai/harness/hybrid_pressure.py) ·
[Checkpoint policies](hybrid_prefix.md)

For longer prompts and edits inside shared text, see the
[bounded replay comparison](bounded_replay.md). It extends this command
with two placement options and separate state copy measurements.

## Start with a small model

```bash
python examples/hybrid_pressure.py
python examples/hybrid_pressure.py --family qwen3_5_moe
coai-bench hybrid-pressure --family qwen3_5
```

The example creates a tiny random model, retimes the middle video group,
clears the entire shared store and continues from the issued batch. One
text request waits while a second request advances by two valid tokens.
The example then duplicates the video request and checks each answer
against a fresh forward with the original pixels.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Video

config = AutoConfig.for_model("qwen3_5_moe")
model = AutoModelForImageTextToText.from_config(config).eval()
store = MultimodalPrefixCache(
    model, max_bytes=131072, max_feature_bytes=65536,
    block_size=16, video_granularity="group",
    hybrid_policy="media", eviction_policy="lfu",
)
engine = QwenVLBatcher(model, max_kv_bytes=1 << 20, prefix_cache=store)
clip = Video(torch.randn(5, 3, 16, 24), [[5], [6, 8], [7]])
rows = [[[36, 37], clip, [9]], [[0, 2, 3]]]
held = engine.prefill(rows, namespace="private-session", reserve_tokens=4)
order = [1, 0, 0]
limit = engine.plan_repack(held, order).minimum_overlap_kv_bytes
answers = engine.repack(held, order, max_overlap_kv_bytes=limit)
del held
_, next_batch = engine.decode(answers, torch.tensor([[40], [41], [42]]))
print(next_batch.attention_bytes, next_batch.recurrent_bytes)
```

Both `qwen3_5` and `qwen3_5_moe` accept the same timestamped clips.
Use normalized CPU tensors and pretokenized text. One timestamp list
belongs to each temporal patch group. The visual merger inserts features
once. The decoder mixes full causal attention and Gated DeltaNet layers.
The [Qwen video API](qwen_batches.md) also supports older Qwen-VL families.
Use `prepare(..., project=True)` without a prefix store for repeated
language runs over identical visual projections. With a store, keep raw
inputs and isolate unrelated users with distinct namespaces.

## Size the state before loading weights

```python
import torch
from coai.inference import QwenVLCacheGeometry
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig

config = Qwen3_5MoeConfig.released("397b-a17b")
geometry = QwenVLCacheGeometry.from_config(config, torch.bfloat16)
print(geometry.payload_bytes(rows=1, slots=4096))
```

The table uses the repository's released configurations and native BF16
attention and convolution tensors. Values are logical bytes for an active
decoder, with FP32 recurrent matrices. No large weights were loaded.

| Preset | Full / linear layers | K/V per slot | Matrix per row | Convolution per row | One row at 4,096 slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 6 / 18 | 12,288 | 18,874,368 | 663,552 | 69,869,568 |
| 35B-A3B | 10 / 30 | 20,480 | 62,914,560 | 1,474,560 | 148,275,200 |
| 122B-A10B | 12 / 36 | 24,576 | 150,994,944 | 2,654,208 | 254,312,448 |
| 397B-A17B | 15 / 45 | 30,720 | 188,743,680 | 3,317,760 | 317,890,560 |

For one row, each full-attention slot holds two tensors of grouped
head width. Each linear layer holds one FP32 matrix per value head.
Its causal convolution keeps the last kernel width minus one valid
samples from the projected query, key and value channels. The original
key-head count determines the convolution input width before expansion.

For N rows and S total physical slots, including padding and reservations,
the [planner](../src/coai/inference/ragged_plan.py) charges
`N * bytes_per_row + S * bytes_per_token`. A masked step consumes a
physical slot while leaving recurrent time unchanged. A new fork adds
another complete recurrent row. A decoder with only linear layers
can use zero bytes per token while still respecting its context limit.

When using `plan_repack` directly, pass the original `parent_rows` and
the complete `parent_kv_bytes` if fixed state is present. The engine
supplies these automatically. The simultaneous copy limit includes
the shared decoder reservation once, the parent including dropped
lanes, and the new state. Future slots count against destination admission.
Keep separate budgets for model weights, scratch space, metadata, visual
features and other active snapshots. The shared tree charges its own
attention segments and complete recurrent snapshots at saved boundaries.
Calling `store.hybrid_info()` also reports the normalized boundary vectors.

## Checkpoint placement and eviction

| Placement | When a restorable state is saved |
| --- | --- |
| `all` | Every complete text block, media boundary and endpoint |
| `media` | Media boundaries and the request endpoint |
| `adaptive` | The endpoint and newly observed shared branch points |
| `terminal` | The request endpoint |

[Eviction policy](prefix_pressure.md) separately chooses which unpinned
leaf to remove. In the replay, a saved checkpoint consumes a complete
FP32 matrix and convolution history, plus the attention segment since
its parent and a normalized boundary vector. An early shared prefix may
have no saved state. In that case the decoder runs from the deepest
available checkpoint. **Replayed** counts the overlapping part of the
computed tokens. Adding it to **Computed** would count the same work twice.

## Measured trade-offs

The [dense trace](benchmarks/hybrid-pressure-qwen35-3060.json) and
[MoE trace](benchmarks/hybrid-pressure-qwen35-moe-3060.json) use tiny
random FP32 models, a single host thread, PyTorch 2.5.1+cu121 and an
RTX 3060 Laptop GPU. Each family ran in its own process. Each model
has one full-attention layer and three linear layers. Each workload
uses a 128 KiB decoder store, a 16 KiB projection allowance, 16-token
text blocks, a 64-token soft prefill limit and the same seed. A complete
media group stays intact even if larger than the soft limit.

Each replay starts empty and serves eight turns across two isolated
namespaces. The first row combines a 64-token text prefix, an image
and five frames. The second row contains three text tokens, including
a visible zero. The trace repeats a request, edits the third frame,
changes the middle timestamp and extends an answer. There are 849
expanded row tokens before prefix reuse. Every row is checked against
an independent unpadded eager history. A separate untimed audit
observes actual decoder input lengths, vision patches, attention KV,
convolution history and the matrix state. FP32 absolute and relative
tolerances are both 0.00003.

**Calls** counts decoder dispatches. **State B** is the maximum logical
recurrent payload observed in the shared store after a turn, excluding
attention and boundary vectors. **ms** is the median of four sums of
eight synchronized prefill times. The order of both policy loops rotates
between trials. Transfer, lookup, vision work, decoder execution and
insertion are timed. Reference checks, hooks, preparation and branch
replay are outside the timer. The harness rejects a timing trial if
its work counters diverge from the audited pass.

| Model | Eviction | Placement | Computed | Replayed | Calls | State B | ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense | lru | all | 576 | 0 | 75 | 97344 | 1440.04 |
| Dense | lru | media | 310 | 1 | 30 | 74880 | 643.81 |
| Dense | lru | adaptive | 566 | 182 | 18 | 52416 | 483.47 |
| Dense | lru | terminal | 729 | 431 | 16 | 37440 | 469.08 |
| Dense | fifo | all | 573 | 0 | 74 | 97344 | 1443.81 |
| Dense | fifo | media | 401 | 1 | 34 | 74880 | 728.43 |
| Dense | fifo | adaptive | 569 | 182 | 19 | 52416 | 486.83 |
| Dense | fifo | terminal | 732 | 431 | 17 | 37440 | 454.12 |
| Dense | lfu | all | 541 | 0 | 72 | 97344 | 1449.29 |
| Dense | lfu | media | 368 | 1 | 29 | 74880 | 672.61 |
| Dense | lfu | adaptive | 545 | 266 | 17 | 44928 | 480.58 |
| Dense | lfu | terminal | 627 | 348 | 14 | 37440 | 404.85 |
| Dense | tlru | all | 544 | 0 | 73 | 97344 | 1536.19 |
| Dense | tlru | media | 319 | 1 | 31 | 74880 | 726.18 |
| Dense | tlru | adaptive | 572 | 248 | 20 | 44928 | 551.60 |
| Dense | tlru | terminal | 738 | 431 | 19 | 37440 | 524.24 |
| MoE | lru | all | 576 | 0 | 75 | 97344 | 1632.02 |
| MoE | lru | media | 310 | 1 | 30 | 74880 | 737.95 |
| MoE | lru | adaptive | 566 | 182 | 18 | 52416 | 508.43 |
| MoE | lru | terminal | 729 | 431 | 16 | 37440 | 449.87 |
| MoE | fifo | all | 573 | 0 | 74 | 97344 | 1661.61 |
| MoE | fifo | media | 401 | 1 | 34 | 74880 | 816.93 |
| MoE | fifo | adaptive | 569 | 182 | 19 | 52416 | 529.03 |
| MoE | fifo | terminal | 732 | 431 | 17 | 37440 | 483.84 |
| MoE | lfu | all | 541 | 0 | 72 | 97344 | 1597.35 |
| MoE | lfu | media | 368 | 1 | 29 | 74880 | 716.99 |
| MoE | lfu | adaptive | 545 | 266 | 17 | 44928 | 470.17 |
| MoE | lfu | terminal | 627 | 348 | 14 | 37440 | 404.60 |
| MoE | tlru | all | 544 | 0 | 73 | 97344 | 1599.17 |
| MoE | tlru | media | 319 | 1 | 31 | 74880 | 752.65 |
| MoE | tlru | adaptive | 572 | 248 | 20 | 44928 | 529.36 |
| MoE | tlru | terminal | 738 | 431 | 19 | 37440 | 514.56 |

On both small models, media checkpoints with LRU used the fewest decoder
tokens. Terminal checkpoints with LFU had the lowest median elapsed time
on this fixture. For dense LRU, terminal placement ran 16 calls against
30 for media placement despite computing more than twice as many tokens.
The result depends on model size, turn distribution, dispatch overhead
and hardware. The trace does not estimate large-checkpoint performance
or a production latency percentile.

The final audit takes the first issued batch through a pause, a masked
hole, a compact fork and two divergent answers. The three new rows own
22,464 bytes of recurrent state and 54,016 bytes of attention KV. They
have 3, 104 and 104 visible tokens. Their next text coordinates are
3, 92 and 92. The [offline comparison](../tests/reference/test_qwen35_retained_parity.py)
also checks both padding sides against Transformers 5.5.4. The reference
keeps a full convolution window. CoAI compares and stores the trailing
samples needed for the next step.

## Reproduce the captures

Choose new output paths. The CLI refuses to replace an existing report.
The independent eager oracle uses quadratic attention.

```bash
coai-bench hybrid-pressure --family qwen3_5 --device cuda --length 64 --seed 711 --repeats 4 --max-bytes 131072 --max-feature-bytes 16384 --max-prefill-tokens 64 --eviction-policies lru fifo lfu tlru --threshold-tokens 32 --output dense.json
coai-bench hybrid-pressure --family qwen3_5_moe --device cuda --length 64 --seed 711 --repeats 4 --max-bytes 131072 --max-feature-bytes 16384 --max-prefill-tokens 64 --eviction-policies lru fifo lfu tlru --threshold-tokens 32 --output moe.json
```

The [report tests](../tests/docs/test_hybrid_pressure_reports.py)
rebuild every table row from individual turns. The implementation uses
the [dense Qwen3.5 reference](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py),
[Qwen3.5 MoE reference](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)
and [vLLM hybrid cache design](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)
for architecture and cache semantics. CoAI owns the batching API,
budget model and comparison trace.
