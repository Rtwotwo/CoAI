# When does a multimodal prefix cache pay off?

[Run the CPU example](../examples/hybrid_cache.py) or use the
[benchmark](../src/coai/harness/hybrid_benchmark.py) with a local dense or
MoE Qwen3.5 checkpoint. Both use single-row prompts, no network calls and
a fixed teacher-forced answer. The default example uses random weights.

```sh
python examples/hybrid_cache.py
coai-bench hybrid-cache --family qwen3_5_moe --tokens 64 --block 16 --policy adaptive --repeats 1 --atol 0.0002
```

## Choose where to keep state

A full-attention layer retains a key and value per position. A Gated
DeltaNet layer retains the end of a causal convolution and a recurrent
matrix. The latter changes in place conceptually as each token arrives.
There is no general way to recover the previous memory by slicing the last
matrix. A match is usable only at a boundary with all three states.

| Policy | Saved boundaries | What a first fork costs |
| --- | --- | --- |
| `all` | Each text block and each complete media item | Read the deepest complete match. Each edge also stores a full recurrent snapshot. |
| `adaptive` | Request ends and branch points discovered during lookup | Replay from the last saved state to the common boundary, promote that state and process the private suffix. |
| `media` | Complete image and video endpoints and the request end | Reuse a media endpoint and recompute any following shared text without promoting the fork. |
| `terminal` | Only the end of each request | An exact hit or aligned extension can resume. A novel interior fork starts at the last complete endpoint. |

`all` remains the default of MultimodalPrefixCache. The benchmark sweeps
all, adaptive and media by default. Pass repeated `--policy` flags to choose
a subset or add terminal. Pass repeated `--block` values to vary the text
granularity independently. A final short block is keyed as a unit. Extending
that partial block changes its identity. The policies operate on complete
blocks and do not infer a partial-token hit.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.harness import build_hybrid_workload

torch.manual_seed(35)
model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_5")).eval()
trace = build_hybrid_workload(model, context_tokens=64)
cache = MultimodalPrefixCache(
    model, block_size=16, hybrid_policy="adaptive", max_prefill_tokens=32,
    max_bytes=1 << 20, max_feature_bytes=1 << 16,
)
for request in trace[:3]:
    result = cache.prefill(request.prompt, namespace=request.namespace)
    print(request.name, result.usage.matched_tokens, cache.hybrid_info().recurrent_bytes)
assert cache.info().hits == 1 and cache.hybrid_info().promotions == 1
```

The [logical index](../src/coai/generation/prefix/hybrid.py) tracks every
block key, including complete pixels and grid metadata via the existing
[media planner](../src/coai/models/vision_language/qwen3_vl/prefix_qwen3_vl.py).
A checkpoint owns only the new K/V between it and its physical parent,
the complete recurrent states, a cursor and the last normalized embedding.
Promoting a new logical ancestor does not rewrite an earlier physical edge.
This may duplicate some K/V, particularly after late forks. The memory
accounting includes the duplicate copies. Keeping immutable edges avoids
combining K/V and memory from different low-precision executions.

The [store](../src/coai/generation/prefix/store.py) evicts least-recently
used leaves while pinning the physical path it extends. A path too large
to store can still run. Evicted routes are pruned. A namespace is mandatory
and must identify the correct isolation domain. The separate visual LRU
can reuse a projection across questions only inside that namespace.
Changing parameters or precision invalidates the store.

`max_prefill_tokens` is a soft per-call limit, distinct from checkpoint
placement. It must hold at least one text block. A larger indivisible image
or video runs alone. A single call may therefore exceed this limit. It is
not a bound on attention workspace or GPU memory. The direct numerical
reference still runs on the full input.

The placement choices are informed by
[SGLang's hybrid checkpoint policies](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx)
and [vLLM's hybrid KV cache manager](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/).
The immutable replay index and soft chunk limit are CoAI implementations.

## Read the report

The [eleven arrivals](../src/coai/harness/hybrid_workload.py) are two
different image sizes followed by a repeated question, a final-token edit,
a middle fork, video insertion, video repeat, a timestamp edit, a short
question, changed pixels on the same grid, a second namespace and a revisit.
`--tokens` counts the synthetic text before the first question. The long
prompt has 17 additional positions. Images and videos stay fixed within a
device as context length varies. Seeded CPU and CUDA generators can differ.

- Timing measures synchronized prefill wall time, with the media already
  packed. The direct baseline also receives packed pixels. Each measured
  repeat starts with an empty store. Trace time is the median of whole
  trace durations. The table includes neither verification nor generation.
- The token hit fraction counts only restored positions. A replayed token
  still executed. A projected image hit saves vision work but does not imply
  that the language prefix matched.
- Peak resident bytes include the prefix tree and feature LRU after each
  arrival. The separate CUDA figure is the peak allocated by PyTorch above
  the starting allocation. Model weights, input data, allocator reservations
  and Python metadata are outside that figure.
- The isolated first-prompt probe estimates the smallest number of further
  identical hits needed to repay the first insert. For positive cold overhead,
  divide it by the saving per exact hit and round up. Zero means the measured
  first insert was already no slower. Null means no exact hit was retained
  or the hit could not repay the measured penalty. Use the actual trace time
  for workloads with edits and evictions.
- The audit runs a fresh store. It recomputes each prompt plus all but the
  last answer ID in one forward pass. For each answer it compares every
  logit, assigned-token log probability, top choice and final cache planes.
  It checks the exact key mask, cursor and owner. Nonfinite results always
  fail. Use `--atol` for an absolute error gate. Without this option, finite
  differences are reported, including changed greedy choices.

## Reproduce the checkpoint run

Use the [Qwen3.5-0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
and the [weight setup](qwen3_5_vl.md#check-a-released-checkpoint). The
experiments below ran with PyTorch 2.5.1+cu121 on an RTX 3060 Laptop GPU.
The shorter traces used 256 MiB for the prefix tree, a 4 MiB projection
cache, 128-token blocks and a 512-token call limit. The longer trace
raised the tree budget to 512 MiB, used 512-token blocks and removed the
call limit. Do not infer a scaling curve from different configurations.

```sh
coai-bench hybrid-cache --device cuda --checkpoint /path/to/Qwen3.5-0.8B --tokens 1024 --block 128 --cache-mib 256 --features-mib 4 --prefill-limit 512 --repeats 3
coai-bench hybrid-cache --device cuda --checkpoint /path/to/Qwen3.5-0.8B --tokens 1024 --block 128 --cache-mib 256 --features-mib 4 --prefill-limit 512 --repeats 3 --fp32
coai-bench hybrid-cache --device cuda --checkpoint /path/to/Qwen3.5-0.8B --tokens 4096 --block 512 --cache-mib 512 --features-mib 4 --policy all --policy adaptive --policy media --policy terminal --repeats 2
```

| Text IDs | Precision | Policy | Whole trace (s) | Tokens reused | Evicted edges | Max retained MiB | Matching choices |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | Stored | Direct | 6.22 | — | — | — | — |
| 1024 | Stored | all | 15.35 | 57.4% | 24 | 254.70 | 32/33 |
| 1024 | Stored | adaptive | 8.51 | 39.8% | 2 | 249.12 | 33/33 |
| 1024 | Stored | media | 12.97 | 21.4% | 6 | 255.28 | 32/33 |
| 1024 | FP32 | Direct | 7.40 | — | — | — | — |
| 1024 | FP32 | all | 13.32 | 55.0% | 26 | 255.94 | 33/33 |
| 1024 | FP32 | adaptive | 5.85 | 39.8% | 3 | 250.89 | 33/33 |
| 1024 | FP32 | media | 14.58 | 21.4% | 8 | 252.57 | 33/33 |
| 4096 | Stored | Direct | 9.77 | — | — | — | — |
| 4096 | Stored | all | 16.17 | 67.4% | 10 | 501.40 | 32/33 |
| 4096 | Stored | adaptive | 12.26 | 40.0% | 0 | 387.95 | 33/33 |
| 4096 | Stored | media | 15.54 | 40.2% | 0 | 480.63 | 32/33 |
| 4096 | Stored | terminal | 9.35 | 39.9% | 0 | 294.96 | 33/33 |

Stored precision means BF16 projections with selected FP32 state and
parameters. The 1,024-token FP32 run matched the unsegmented top choice at
all 33 positions under all three policies. Its largest absolute logit
deviation was 1.89e-5. In stored precision, `all` and `media` changed one
choice on `image_change` at each context length. Reordering computation can
change rounding. A matching winner alone cannot establish equivalence of
the distributions or the cache. Inspect the per-request deviations.

[Trace the changed token](../notebooks/README.md#can-a-cache-miss-change-the-next-token)
through 22 execution paths. The stored-precision full pass tied the top
two candidates. Splitting prompt and decode changed the eager winner even
with cross-request reuse disabled.

On the 4,096-token trace, each first prompt had 4,113 physical tokens.
The retained K/V for it occupied 50,540,544 bytes under every policy.
The recurrent state alone occupied 214,917,120 bytes for `all` versus
19,537,920 bytes for `adaptive` or `terminal`. The latter two used one
cold decoder call instead of eleven. The direct first prompt took
1,606.69 ms. The terminal strategy took 2,289.30 ms cold and 22.77 ms for
an exact repeat, recovering the measured first-insert penalty on one repeat.
Across the complete edited trace it took 9.35 seconds versus 9.77 seconds
direct. That small difference is sensitive to timing noise. The higher
token hit fraction of `all` did not offset its extra decoder calls.

The traces use synthetic data and short answers. They are local measurements,
not general throughput estimates. The raw reports retain all timing samples.

- [As stored, 1,024 text IDs](benchmarks/hybrid-qwen35-bf16-1024.json)
- [FP32, 1,024 text IDs](benchmarks/hybrid-qwen35-fp32-1024.json)
- [As stored, 4,096 text IDs](benchmarks/hybrid-qwen35-bf16-4096.json)
