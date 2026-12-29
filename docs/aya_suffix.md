# Batched suffix prefill for Aya Vision

A single request batch can include a repeated question, a new question about
a familiar image, a new crop, and text alone. For [Aya Vision](aya_vision.md)
with Cohere or Cohere2, the prefix store can now match all rows before it
executes a decoder layer. Fully matched rows go straight to the vocabulary
head. The scheduler groups the remaining queries by their uncached length.

[Run the example](../examples/aya_suffix.py) or try the local replay.

```sh
python examples/aya_suffix.py --family cohere2
coai-bench aya-suffix --tokens 128 --scenario mixed
```

## Use the cache

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from coai.generation import MultimodalPrefixCache, SuffixBatchConfig
from coai.harness import MultimodalHarness

config = AutoConfig.for_model("aya_vision")
model = AutoModelForImageTextToText.from_config(config).eval()
pack = AyaVisionProcessor(config)
tree = MultimodalPrefixCache(
    model, block_size=2, max_bytes=1 << 20, max_feature_bytes=1 << 18,
    coalesce_kv=True, media_staging_bytes=65536,
)
budget = SuffixBatchConfig(max_forward_tokens=128, max_rows=8, max_padding_fraction=0.25)
a, b = torch.randn(2, 3, 16, 16)
old = [[1], a, [4, 5]]
tree.prefill(pack([old]), namespace="session")
batch = pack([old, [*old, b, [7, 8]], [[1, 9, 10]]])
issued = tree.prefill(batch, namespace="session", suffix_batch=budget)
assert issued.usage.matched_tokens == (7, 7, 0)
assert issued.suffix_plan.hits == (0,)
print(issued.suffix_plan.groups)
logits, state = model.decode(torch.tensor([[6], [9], [12]]), issued.cache)

harness = MultimodalHarness(model)
prefix = harness.prepare(batch, prefix_cache=tree, namespace="session", suffix_batch=budget)
answers = torch.randint(20, 100, (3, 2, 5))
scores = harness.score(prefix, answers, shared=True)
expected = harness.teacher_force(batch, answers)
torch.testing.assert_close(scores.log_probs, expected.log_probs, atol=1e-5, rtol=3e-5)
```

Pass whole crops and contiguous left-padded rows. Use different namespaces
for distinct isolation boundaries. The default path remains serial. Provide
`suffix_batch` to enable grouping. Set all query limits inside that object.
The existing `batch_dense` and hybrid checkpoint policies are separate modes.

## What the limits mean

The [planner](../src/coai/generation/prefix/suffix_plan.py) sorts incomplete
requests by suffix length and then by matched length. Dynamic programming
chooses a partition of that ordering. Among feasible contiguous groups it
minimizes decoder calls, then the sum of rectangular query-by-key areas,
then unused query slots. These are scheduling costs. A device can prefer
a different partition.

| Option | Applies to |
| --- | --- |
| `max_forward_tokens` | Number of rows times the longest new suffix in a single call, including padding |
| `max_rows` | Number of incomplete requests in a group |
| `max_padding_fraction` | Fraction of padded query slots per group, from zero up to but excluding one |
| `max_bytes` | Resident tree payload, including the hidden states at reusable boundaries |
| `max_feature_bytes` | Persistent projected crops, independent of contextual KV |
| `media_staging_bytes` | Temporary raw crop transfer budget for content hashing. Zero selects individual transfers |

A suffix larger than the token budget raises an error before decoding. A
complete hit can exceed the query budget. The padded history plus padded
suffix must fit the model context, even if the longest prefix and longest
suffix belong to different rows. The query budget does not bound attention
workspace, image encoding, private result storage or the lifetime of borrowed
tree allocations. Use smaller groups to constrain workspace.

## How the prefix is restored

The [executor](../src/coai/generation/prefix/suffix.py) matches every row
against the tree at call entry. The match counts describe that snapshot.
Two duplicate cold prompts still count as separate decoder requests.
Within a group each distinct missing crop is encoded once, even if there
is no persistent projection budget. A later group can reuse a resident
projection. Its keys include the input geometry, dtype and crop contents.

The cached keys end immediately before the new queries. The executor
left-pads the history and right-pads the queries. Each row starts rotary
positions from its own logical cursor. This keeps a local window contiguous
through the prefix boundary. Both kinds of padding are removed before the
executor inserts a row into the persistent tree.

Hot rows read directly from the borrowed tree segments into the final
per-layer buffers. Consecutive layers with equal retention lengths share
a private allocation. No view of a local tail pins the full archive.
A concurrent CUDA reader must acquire the result through the existing
`handoff()` protocol. The cache holds its store lock throughout matching,
reading and publication. If one row evicts another row's parent, the
executor still reads the original tensor views. It skips insertion when
it cannot reconstruct every missing boundary. A later request can recompute
that path normally.

This is a CoAI implementation. Its prefix ownership and image key policies
draw on [SGLang](https://arxiv.org/abs/2312.07104) and
[vLLM automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## GPU measurements

The [benchmark](../src/coai/harness/vlm/aya_suffix.py) uses a random
four-layer FP32 Cohere2 model with a window of 32 on an RTX 3060 Laptop GPU.
The eight requests use 1, 2, 1, 3, 1, 1, 2 and 0 normalized 16 by 16 crops.
The question length in the run name is the maximum. Two requests are
complete hits, three extend a known prefix and three are cold in mixed mode.
Hot mode seeds every request. Cold mode starts with empty stores.

The benchmark compares prefill against an uncached batched forward, checks
every visible KV entry and verifies continuation logits and ragged candidate
probabilities against full teacher forcing. It also checks the winning
answers and counts actual tower and decoder calls. The timer excludes those
checks and the setup that seeds each cache. Each path has two warmups and
seven synchronized samples. Peak is the maximum increase in allocated CUDA
tensor memory over the respective sample baseline. It excludes resident
allocations already present at that baseline.

| Run | Cache | Serial ms | Serial peak MiB | Grouped ms | Grouped peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | cold | 315.88 | 1.65 | 116.57 | 1.39 |
| 128 | mixed | 229.97 | 1.38 | 126.40 | 1.30 |
| 128 | hot | 37.13 | 1.14 | 79.33 | 0.24 |
| 1024 | cold | 2169.97 | 11.24 | 715.39 | 10.30 |
| 1024 | mixed | 1620.54 | 9.28 | 561.09 | 10.43 |
| 1024 | hot | 154.40 | 7.82 | 131.81 | 1.17 |
| staged-128 | cold | 263.28 | 1.65 | 80.09 | 1.39 |
| staged-128 | mixed | 171.03 | 1.38 | 72.80 | 1.30 |
| staged-128 | hot | 19.06 | 1.14 | 9.85 | 0.24 |

In the 1024 mixed run, six decoder calls became two. The batches processed
2,322 valid tokens plus 18 padding slots. Peak allocation increased by
1.15 MiB. In the 128 hot run, grouping took longer despite using less
temporary storage. The staged run uses a 64 KiB host transfer budget for
both paths. It ran separately and timings varied between runs. Use the raw
samples when choosing settings for a new device. This synthetic workload
does not establish production throughput or speed on pretrained weights.

Raw reports cover [128 tokens](benchmarks/aya-suffix-128-3060.json),
[1024 tokens](benchmarks/aya-suffix-1024-3060.json) and
[128 tokens with staged transfers](benchmarks/aya-suffix-staged-128-3060.json).
Each includes persistent tree, projected crop and live KV bytes separately.

```sh
coai-bench aya-suffix --device cuda --tokens 128 --warmup 2 --repeats 7 --output run128.json
coai-bench aya-suffix --device cuda --tokens 1024 --warmup 2 --repeats 7 --output run1024.json
coai-bench aya-suffix --device cuda --tokens 128 --media-staging-bytes 65536 --warmup 2 --repeats 7 --output staged.json
```

## Stream prefix KV under a byte budget

Set `SuffixBatchConfig(max_prefix_kv_bytes=32768)` to read matched columns
one layer at a time. The default keeps the grouped dense path. This option
applies to inference on Aya Vision with Cohere or Cohere2. The decoder
folds query groups into the time dimension, then combines historical
tiles and new keys with one online softmax per query. The prefix tree
receives only new columns. Each live decoding cache owns its own storage.

The budget covers one reusable FP32 history tile. A column costs
`2 * rows * kv_heads * head_dim * 4` bytes. The scheduler splits groups when
a single column would exceed the budget and rejects an impossible singleton.
A three-row group with two KV heads and width eight can read 85 columns at
once under 32 KiB. Complete hits, cold groups and local-only decoders with a
one-token window need no history tile. Check `result.suffix_plan.prefix_workspace_bytes`
for the largest scheduled tile. A value of `None` means a dense history
was used. The limit excludes new projections, scores, masks, persistent
tree storage, image features and live decoding caches.

```sh
python examples/aya_suffix.py --max-prefix-kv-bytes 1024
coai-bench aya-suffix --device cuda --tokens 1024 --scenario mixed --max-prefix-kv-bytes 32768 --media-staging-bytes 65536 --warmup 1 --repeats 6 --output streamed.json
```

The [three-way replay](benchmarks/aya-streamed-3060.json) used the same eight
synthetic requests and random FP32 parameters on an RTX 3060 Laptop GPU.
Each path had one warmup and six synchronized samples with rotating execution
order. All three used a 64 KiB media staging budget. Compare paths within
this run because the earlier 1024-token table used different staging settings.

| Path | Median ms | Incremental peak MiB | History tile bytes |
| --- | ---: | ---: | ---: |
| serial | 259.85 | 9.28 | n/a |
| grouped | 121.46 | 10.43 | n/a |
| streamed | 279.91 | 4.47 | 32640 |

All paths picked the same candidates as teacher forcing. Streamed prefill
reduced peak allocated memory at the cost of additional tile reads and
kernel launches. Use dense grouping for latency on this workload. Measure
both paths on the target device before choosing a budget.
