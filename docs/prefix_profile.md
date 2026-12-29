# What survives a multimodal prompt edit?

[Implementation](../src/coai/generation/prefix) · [Benchmark](../src/coai/harness/kv/prefix_profile.py) · [Ownership tests](../tests/harness/test_prefix_profile.py)

A prefix tree can reuse decoder state only when every preceding block
matches. The separate vision store can reuse independent projected patches
when the same image or video occurs in a different prompt. These two
decisions can differ even when all the pixel values are identical.

| Change | Gemma 3 | Qwen3-VL | LoopVL |
| --- | --- | --- | --- |
| Identical request in the same namespace | Reuse prompt KV | Reuse prompt KV | Reuse every visit's KV |
| Last question tokens | Retain complete preceding blocks | Retain complete preceding blocks | Repeat the recurrent stack with cached image features |
| Text before the image or clip | Reuse projections | Reuse projections including DeepStack | Reuse projections |
| Last timestamp inside a video | No video input | Reuse projected clip and recompute contextual video KV | No video input |
| Changed pixels | Invalidate the changed view and its descendants | Invalidate the changed media item and its descendants | Rebuild the prompt and project the changed image |

These choices follow the [Gemma 3 image attention mask](gemma3.md),
[Qwen3-VL temporal layout](qwen3_media_cache.md) and
[LoopVL prompt visibility](recurrent_depth.md).
The store uses [tree-structured prefix matching](https://arxiv.org/abs/2312.07104)
and [content-aware media identifiers](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## Reproduce the study

```sh
coai-bench prefix --family gemma3 --device cuda --text-length 128 --image-size 32 --block-size 16 --warmup 2 --repeats 6 --profile
coai-bench prefix --family loopvl --device cuda --text-length 128 --image-size 32 --block-size 16 --warmup 2 --repeats 6 --profile
coai-bench prefix --family qwen3_vl --frames 5 --device cuda --text-length 128 --image-size 32 --block-size 16 --warmup 2 --repeats 6 --profile
```

Use `--device cpu` for an offline CPU run. Add `--output report.json` to
create a new report. Each transition starts from a cleared namespace and
one identical priming request, except for the cold case which starts
empty. The benchmark rotates the order of three implementations. Each
receives the same target, batch shape, precision and model parameters.
A changed question is never used to prime its own timing. Input packing
and priming are outside every timed interval.

The following numbers are **end-to-end prefill medians in milliseconds**
from the `transitions` section. The tiny FP32 models have random weights.
These measurements used a single RTX 3060 Laptop GPU and PyTorch 2.5.1+cu121.
Compare columns within a row. Each row has its own uncached baseline.
The raw files include all six samples, verification errors and budgets.

| Model and raw data | Transition | Decoder slots recomputed | Fresh | Packed tree | Separate tree |
| --- | --- | ---: | ---: | ---: | ---: |
| [Gemma 3](benchmarks/gemma3-stages-3060.json) | Cold | 149 | 29.91 | 37.86 | 40.22 |
| Gemma 3 | Identical | 0 | 27.72 | 5.12 | 5.26 |
| Gemma 3 | Changed question | 3 | 28.78 | 28.97 | 29.76 |
| Gemma 3 | Changed header | 149 | 38.80 | 36.39 | 42.23 |
| [Qwen3-VL](benchmarks/qwen3_vl-stages-3060.json) | Cold | 191 | 34.36 | 49.38 | 47.80 |
| Qwen3-VL | Identical | 0 | 39.36 | 7.29 | 5.57 |
| Qwen3-VL | Changed question | 2 | 42.64 | 30.05 | 25.25 |
| Qwen3-VL | Changed header | 191 | 38.30 | 31.56 | 37.99 |
| Qwen3-VL | Changed timestamp | 188 | 37.95 | 36.91 | 39.85 |
| [LoopVL](benchmarks/loopvl-stages-3060.json) | Cold | 195 | 122.01 | 132.10 | 136.93 |
| LoopVL | Identical | 0 | 118.44 | 6.83 | 8.97 |
| LoopVL | Changed question | 195 | 97.97 | 94.01 | 89.80 |
| LoopVL | Changed header | 195 | 89.31 | 89.86 | 97.37 |

All three models paid an insertion cost on cold requests. Packing helped
some workloads, especially the many logical layers in an exact LoopVL hit.
The separate layout was faster on this small Qwen3-VL exact-hit trial.
Do not assume the preferred layout transfers across devices or widths.
The controls compare prediction logits, valid K and V at every logical
layer, masks, next positions and three further decoded tokens against
fresh computation. The reported medians exclude these correctness checks.

## Read the timing breakdown

The harness separately replays each cached transition under explicit
[CUDA synchronization](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html).
It tracks **exclusive** time. The parent clock pauses during nested phases.
A CPU-only fingerprint can include the device-to-host transfer of pixel
bytes. The remaining plan phase covers prompt and layout validation.
The vision phase runs only for independent projection misses. A complete
hit skips projection lookup and decoder execution entirely.

- `revision` covers the model, tensor and backend checks. `lookup` only
  traverses the tree and refreshes its leaf ordering.
- `materialize` creates private KV for the matched path. `insert` copies
  previously missing segments and enforces the tree budget.
- `projection_lookup` includes feature gathering and insertion outside
  `vision`. `decoder` covers unseen suffix computation. `head` projects the
  final hidden state. `restore` repacks the batch and trims local windows.
- `request` is remaining work, including harness bookkeeping. The sum of
  exclusive times matches the traced total **per repetition**. Synchronizing
  between phases perturbs dispatch. Use the separate latency samples to
  evaluate performance, and avoid adding medians.

In the Gemma 3 changed-question replay, three unseen positions still
required a full pass through all layers. The median traced decoder cost
was 22.26 ms, compared with 1.83 ms for planning and 0.42 ms for content
fingerprints. Reducing the token count did not yield a proportional latency
reduction on this small model.

## Trace one application request

```python
import torch
from coai import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3Processor
from coai.generation import MultimodalPrefixCache
from coai.generation.prefix import profile_prefix

config = Gemma3Config()
model = Gemma3ForConditionalGeneration(config).eval()
prompt = Gemma3Processor(config)([[[2], torch.rand(3, 16, 16), [7]]])
cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
cache.prefill(prompt, namespace="demo")
with profile_prefix(model.embedding.weight.device) as trace:
    hit = cache.prefill(prompt, namespace="demo")
assert hit.usage.computed_tokens == 0 and "decoder" not in trace.calls
print(trace.milliseconds)
```

A packed edge owns an allocation of K and V planes for uniform layer
geometries. Each caller gets a fresh snapshot. The separate layout
(`packed_kv=False`) copies layers individually. Heterogeneous dtypes or
shapes take this fallback automatically. Gemma 3 keeps issued layers
independent so global layers cannot pin discarded local history.
Counters measure logical payload. They exclude temporary allocations,
returned snapshots, Python objects and allocator overhead. Supply a
distinct namespace per isolation boundary, and avoid concurrent model
updates or changes to attention backends during a request.
