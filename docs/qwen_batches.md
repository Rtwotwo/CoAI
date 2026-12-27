# Retain Qwen video prompts and fork text answers

Use [QwenVLBatcher](../src/coai/inference/qwen.py) when requests have
different media, prompt lengths and generation schedules. It retains the
native full-history decoder state and exposes logits in the original
request order. The same API supports two different video clocks.

Both dense and MoE Qwen3.5 use timestamp tokens like Qwen3-VL.
[Size and fork hybrid batches](hybrid_pressure.md) when the decoder
also retains Gated DeltaNet state.

For an intentionally undersized store, [compare eviction policies](prefix_pressure.md)
on the same requests across independent namespaces.

| Family | Video input | What changes after a time edit |
| --- | --- | --- |
| [Qwen2.5-VL](qwen2_5_vl.md) | Frames and seconds per temporal grid step | The same number of keys can have a different next rotary coordinate. |
| [Qwen3-VL](qwen3_media_cache.md) | Frames and one sequence of timestamp IDs per temporal group | Changing a timestamp can change both token count and rotary time. |

## Run offline

```bash
python examples/qwen_batches.py
coai-bench qwen-batches --family qwen2_5_vl --length 64 --repeats 1
coai-bench qwen-batches --family qwen3_vl --length 64 --repeats 1
```

The [example](../examples/qwen_batches.py) edits only time, lets a text
request wait and branches the video request into two answers. It checks
each continuation against a fresh unpadded prefill. The models have
random weights and use synthetic, normalized CPU tensors. IDs are already
tokenized. For real media use the appropriate native processor conventions
for normalization, timing and patch geometry.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_vl import Video

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
engine = QwenVLBatcher(model, max_kv_bytes=2**20, max_batch_size=2)
clip = Video(torch.randn(5, 3, 16, 16), [[9], [10], [11]])
rows = [[[32, 33], clip, [34]], [[0, 35]]]
prepared = engine.prepare(rows, project=True, reserve_tokens=4)
batch = engine.prefill_prepared(prepared)
_, paused = engine.decode(batch, torch.tensor([[36], [0]]),
                          attention_mask=torch.tensor([[True], [False]]))
del batch
order = [1, 0, 0]
limit = engine.plan_repack(paused, order).minimum_overlap_kv_bytes
branches = engine.repack(paused, order, max_overlap_kv_bytes=limit)
del paused
_, resumed = engine.decode(branches, torch.tensor([[37], [38], [39]]))
print(resumed.visible_lengths, resumed.next_positions)
```

## Select a reuse boundary

- For one prompt, call `prefill(rows)`. For repeated language runs over
  exactly the same media, prepare once with `project=True`. This retains
  Qwen3-VL DeepStack inputs along with the final visual embeddings.
- For edits across requests, pass a `MultimodalPrefixCache` bound to the
  same model, leave `project=False` and supply a private `namespace` on
  prefill. Use clip boundaries for Qwen2.5-VL. With Qwen3-VL,
  `video_granularity="group"` also preserves complete earlier groups
  within an edited clip. Reusing projected pixels still requires rebuilding
  subsequent language states whenever their positions or context changed.
- Preparation owns CPU inputs. The token mask determines visibility,
  including a real token whose ID equals the padding ID. Padding defaults
  to the left. Set `padding_side="right"` explicitly for the opposite layout.
- Decode accepts only text IDs on the model device. Ignore scores at
  masked steps. A fully paused row keeps its previous next-token scores.
  Dropped rows disappear from the repacked state. Repeated indices create
  independent copies. Prefix hit counters describe prefill and are cleared
  on repack.

## Admission and ownership

`visible_lengths` counts chronological keys. `next_positions` gives the
next text coordinate. Masked slots consume storage without advancing time.
An absolute time stride can also exhaust rotary context before the key
limit. Qwen2.5-VL checks both limits before projection, before decode and
when reserving more space for selected branches. Its interval conversion
follows the pinned Transformers implementation. Fractional intervals
should be checked against that version before transferring a pipeline.

`max_kv_bytes` includes the decoder prefix store's configured reservation
and one active batch. The [transition planner](llava_repack.md) can also
limit coexistence of the source and destination. The minimum overlap is
the resident reservation plus source KV plus compacted destination KV.
Future reservations count against admission, not current allocations.
Budget separately for projected media, other retained snapshots, scores,
weights and temporary activations. Release old references when finished.

Use one evaluation-mode model in a single native dtype, without autocast,
on one CPU or CUDA device. Keep CUDA work on the owning stream. Sliding
history is unsupported. Recreate the batcher and cache when changing
weights. Never mix private namespaces across tenants.

## Measured video edits

The [harness](../src/coai/harness/qwen_batches.py) uses one long image
and five-frame video request alongside a three-token text prompt, an
image prompt and a short clip. The long prompt starts with 1,024 text
tokens. Each request has a distinct initial ID to exclude accidental
same-batch prefix sharing. The three variants are an unchanged replay,
a time edit and a sign reversal of the third frame. The time edit halves
the Qwen2.5-VL interval or adds two Qwen3-VL timestamp IDs.

| Family | Variant | Recomputed tokens | Direct ms | Reuse ms | Direct MiB | Reuse MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL | original | 0 | 40.42 | 10.88 | 24.73 | 1.73 |
| Qwen2.5-VL | retime | 22 | 41.68 | 19.53 | 24.73 | 1.97 |
| Qwen2.5-VL | frame | 22 | 41.34 | 25.69 | 24.73 | 1.97 |
| Qwen3-VL | original | 0 | 60.07 | 12.41 | 25.36 | 2.59 |
| Qwen3-VL | retime | 23 | 58.79 | 25.58 | 25.38 | 2.62 |
| Qwen3-VL | frame | 20 | 62.09 | 35.19 | 25.36 | 2.61 |

Recomputed tokens count the decoder suffix across all four requests on
the reuse path. Both time edits needed zero new visual projections. Each
frame edit needed one. In Qwen2.5-VL, changing the interval left 1,065
visible keys while moving the first cursor from 1,054 to 1,046. In
Qwen3-VL, the same row grew from 1,074 to 1,076 keys, and the cursor
advanced from 1,055 to 1,057.

[Qwen2.5-VL samples](benchmarks/qwen2-5-batches-3060.json) and
[Qwen3-VL samples](benchmarks/qwen3-batches-3060.json) were captured in
separate processes on an RTX 3060 Laptop GPU, PyTorch 2.5.1+cu121,
FP32, one host thread, tiny random weights. Each cell uses the median of
six synchronized times or the maximum incremental allocated peak in MiB.
Every case runs once at each schedule position. Both paths start with
the original prefix resident. The direct path bypasses it. Priming,
preparation, branch replay and oracle validation are outside timing.
Transfer, cache lookup where applicable, uncached vision work and
language prefill are inside. The peak excludes baseline allocations,
including the resident store. These are warm replay measurements for
this fixture only. Cold latency and trained-model throughput remain
unmeasured.

```bash
coai-bench qwen-batches --family qwen2_5_vl --device cuda --length 1024 --seed 711 --repeats 6 --output q25.json
coai-bench qwen-batches --family qwen3_vl --device cuda --length 1024 --seed 711 --repeats 6 --output q3.json
```

Choose new file paths. Use shorter inputs if the independent quadratic
eager reference exceeds available memory. CPU runs report null GPU peaks.

## Numerical checks and sources

For every measured output the harness compares the mask, cursor,
next-token logits and each layer's visible K and V to eager singletons
with FP32 absolute and relative tolerances of 0.00003. Separate branch
checks remove holes, discard one request, resume a paused row and
continue two copies with different tokens. The final text coordinates
are checked on all three axes. The [offline reference tests](../tests/reference/test_qwen_retained_parity.py)
load the same tiny weights into Transformers 4.57.3 and replay raw
unpadded histories with both padding choices on the CoAI side.

BF16 depends on the attention backend. In the seed 711 Qwen3-VL fixture,
an ordinary singleton on this GPU showed a maximum absolute key
difference of 0.02734375 between SDPA and eager. The same-backend
[BF16 test](../tests/inference/test_qwen_retained.py) checks exact
equality of retained projections and grouped native prefill. It checks
the cross-backend RMS error separately. Do not infer bitwise equality
between different kernels from the FP32 table.

The model clocks follow the [Qwen2.5-VL report](https://arxiv.org/abs/2502.13923)
and [Qwen3-VL report](https://arxiv.org/abs/2511.21631).
The pinned comparison implementations are
[Qwen2.5-VL](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
and [Qwen3-VL](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py).
The scheduling and accounting above are CoAI utilities.
