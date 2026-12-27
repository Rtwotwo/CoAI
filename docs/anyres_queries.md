# LLaVA language prefill and query tiling

A single LLaVA-NeXT request can contain thousands of image positions even
after CLIP has finished. The decoder attends to the fused positions. Start
with SDPA. If a padded batch still needs too much temporary memory, set
`text_query_chunk_size` to cap the number of query rows in each call.
Measure both policies on your own input lengths.

[Runnable two-image example](../examples/anyres_queries.py) · [Benchmark](../src/coai/harness/anyres_queries.py) · [Attention primitive](../src/coai/nn/attention/autoregressive/tiled.py)

## Run locally

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor

config = AutoConfig.for_model("llava_next", attention_backend="sdpa", text_query_chunk_size=32)
model = AutoModelForImageTextToText.from_config(config).eval()
image = torch.rand(3, 32, 32)
prompt = LlavaNextProcessor(config)([[[1, 3], image, [5]]])
logits, cache = model.prefill(**prompt, max_tiles_per_call=2)
scores, continued = model.decode(torch.tensor([[6, 7]]), cache)
assert continued.length == cache.length + 2
```

The three LLaVA families accept the same optional decoder setting. Existing
configurations keep their original backend. Choose `attention_backend="sdpa"`
to enable the optimized path. Omitting the query size allows a single SDPA call.
The option is keyword-only, survives native checkpoint reload and adds no
weights. `output_attentions=True` requests a full probability matrix, so it
uses the ordinary diagnostic path.

- `text_query_chunk_size` counts positions in the combined sequence. An
  image can straddle two attention calls. Each layer rotates the full input
  once and appends grouped K and V once. A tile can read every valid key
  preceding its end. Training may retain per-tile intermediates for backward.
- [CLIP microbatching](anyres_budget.md) controls how many independent
  views enter the vision encoder at once. `max_tiles_per_call` applies to
  LLaVA-NeXT still images. Both options can be used together.
- The prefix cache retains full physical visibility and position metadata.
  A cache hit can save decoder work without saving any storage in a newly
  issued private snapshot. A prefix shared across requests should use a
  namespace appropriate to the data owner.

## Causal alignment

For a retained history of length H, query i may read through key H + i.
A square prompt with no masked keys can use the ordinary causal flag.
A rectangular suffix needs lower-right alignment. Even an unpadded suffix
may follow a padded prefix. The decoder checks all retained keys before
omitting the explicit key mask on a multi-token read.

On supported PyTorch versions, unpadded CUDA inference requests a
[lower-right bias](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py)
for rectangular attention. PyTorch chooses the kernel. Older installations
and the portable tiled path can construct the same visibility explicitly.
A one-row tile with no holes can read all keys up to its end. In a padded
batch the tiled path masks invalid columns and clears fully masked rows.
The [kernel tests](../tests/nn/test_tiled_causal.py) exercise suffix alignment
and the [model tests](../tests/models/test_llava_query_tiling.py) inspect the
actual tile boundaries. A [Transformers 4.57.3 comparison](../tests/reference/test_llava_next_parity.py)
covers visible logits, training gradients and a five-token cached suffix.

## Reproduce the edit trace

```bash
python examples/anyres_queries.py
coai-bench anyres-queries --device cpu --repeats 1
coai-bench anyres-queries --device cuda --length 512 --steps 4 --tile-size 64 --max-tiles 2 --query-chunk-size 128 --seed 314 --repeats 6 --output trace-128.json
```

Use a new filename for each run. Repeat with `--query-chunk-size 512` to
change the decoder tile size. The CLI selects one host thread. Each policy
gets identical FP32 parameters and one untimed warm-up. The three policies
rotate the first position cyclically. Each trial begins with an
empty prefix store. The two images measure 64 × 128 and 128 × 128 pixels.
The 512-token leading text and both images produce 2,611 physical positions.

The projected pass times language prefill with shared, precomputed image
features. The following four requests start from processor tensors, with
image encoding and cache lookups inside the timer. Text editing changes
the separator immediately before the second image. The pixel edit then
changes the second image's top-left corner.

| Request | Reused KV positions | Views encoded | What changes |
| --- | ---: | ---: | --- |
| Cold | 0 | 8 | The store receives both images |
| Text edit | 1,297 | 0 | The second projection is reused after the changed token |
| Pixel edit | 1,298 | 2 | Three unchanged detail views hit the tile cache |
| Restore | 2,611 | 0 | The original path is still resident |

The independent eager oracle starts from raw processor pixels. Every policy
checks the full vocabulary logits at all prompt positions before timing.
After each timed forward, the harness checks the key mask, position cursor,
every layer's K and V, the first text token and four more greedy predictions.
These comparisons run outside timing. A mismatch or an unexpected hit count
fails the run. Token equality alone would miss subtle errors on random weights.

## RTX 3060 Laptop results

These are tiny synthetic, two-layer, width-32 decoder runs using PyTorch
2.5.1+cu121. Allocation means the maximum live CUDA tensor bytes above the
start of the individual phase, including the new private KV. Each phase
starts at the same allocation across policies. CPU memory, reserved memory
and weight loading are outside this measure.

| Phase | Explicit SDPA before (MiB) | SDPA now (MiB) | 128-row SDPA now (MiB) | SDPA now (ms) | 128-row SDPA now (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projected | 61.56 | 4.59 | 4.59 | 13.32 | 35.44 |
| Cold | 62.09 | 5.12 | 5.12 | 45.48 | 68.84 |
| Text edit | 32.15 | 3.00 | 3.00 | 19.89 | 35.69 |
| Pixel edit | 32.35 | 3.23 | 3.23 | 26.70 | 42.53 |
| Restore | 0.66 | 0.66 | 0.66 | 5.67 | 5.41 |

The table reports maximum incremental allocation and median elapsed time
over six trials. The earlier implementation at `bcd21c2` already used
boolean comparisons instead of an integer distance grid. Omitting redundant
masks in `aa283b9` reduced the projected SDPA allocation by about 92.5%.
On this unpadded trace, explicit 128-row tiles added launch overhead and
saved no additional peak memory. Prefer ordinary SDPA for this input.
The explicit eager path peaked at 346.94 MiB for projected prefill.

The 512-row run also measured 4.59 MiB for both SDPA paths. Latency varied
between runs on this laptop. Compare medians within the same capture.
For mixed lengths see [retained batches](llava_batches.md), which measure
both padded and unpadded groups under one KV ceiling. Full-size released
weights and training memory require separate measurements.

| Query rows | Earlier implementation | Optimized implementation |
| --- | --- | --- |
| 128 | [Explicit masks](benchmarks/anyres-queries-128-3060.json) | [Implicit when eligible](benchmarks/anyres-queries-implicit-128-3060.json) |
| 512 | [Explicit masks](benchmarks/anyres-queries-512-3060.json) | [Implicit when eligible](benchmarks/anyres-queries-implicit-512-3060.json) |
