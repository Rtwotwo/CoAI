# Share attention pages across video answers

Four candidate answers to the same clip can share attention storage even
when their convolution windows and recurrent matrices must stay separate.
This option is available for the native Qwen3.5 dense and MoE decoders.
It is off by default. It helps when duplicate attention histories would
otherwise evict answers that a later request needs.

[Offline example](../examples/hybrid_sharing.py) ·
[Page ownership](../src/coai/generation/prefix/hybrid_pages.py) ·
[Experiment](../src/coai/harness/hybrid_sharing.py) ·
[Checkpoint placement](bounded_replay.md)

## Run a paired comparison

```bash
python examples/hybrid_sharing.py
python examples/hybrid_sharing.py --family qwen3_5_moe
coai-bench hybrid-sharing --family qwen3_5 --length 128 --answers 4
```

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Video

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_5")).eval()
store = MultimodalPrefixCache(
    model, max_bytes=1 << 20, max_feature_bytes=1 << 16,
    block_size=16, max_prefill_tokens=64, hybrid_policy="terminal",
    video_granularity="group", share_hybrid_kv=True,
)
engine = QwenVLBatcher(model, max_kv_bytes=2 << 20, prefix_cache=store)
clip = Video(torch.randn(5, 3, 16, 24), [[5], [6], [7]])
prefix = [list(range(32, 96)), torch.randn(3, 16, 24), [32], clip]
rows = [[*prefix, [8, end]] for end in (9, 10, 11, 12)]
first = engine.prefill(rows, namespace="review", reserve_tokens=2)
hit = engine.prefill(rows, namespace="review", reserve_tokens=2)
assert hit.matched_tokens == hit.plan.lengths
torch.testing.assert_close(first.logits, hit.logits, atol=0, rtol=0)
info = store.hybrid_info()
print(info.attention_bytes, info.shared_attention_bytes, info.mismatched_pages)
store.clear()
scores, continued = engine.decode(hit, torch.tensor([[21], [22], [23], [24]]))
assert continued.appended == 1
```

Use a distinct namespace for each isolation domain. As with the
[original store](hybrid_prefix.md), switch to evaluation mode before
prefill. Configuration and weight changes invalidate the resident tree.
Keep external mutations and training synchronized with inference.

## Which data can share storage?

1. A logical block key includes its entire preceding path. Text, grids,
   normalized media and temporal boundaries participate through the model's
   prefix plan. Separate namespaces never use the same resident page.
2. A candidate key allows a comparison. Every full-attention layer must
   agree on shape, device, dtype and all K and V bytes. Equal floating-point
   values with different bit patterns stay separate. The pool can retain
   several numerical variants of one logical block. This matters when
   chunks or routed experts change low bits during replay.
3. The store clones only new attention blocks. Each checkpoint still owns
   a normalized boundary vector, its exact recurrent matrices, convolution
   history and positional cursor. A matching page alone cannot resume a
   Gated DeltaNet stream. The [replay policy](bounded_replay.md) chooses the
   deepest usable checkpoint.
4. An edge is charged for its private tensors and previously unowned pages.
   Each pinned path must fit in full. If the last resident owner of a
   candidate is evicted during admission, the incoming edge must pay for
   that page again. Namespace and global limits use the same accounting.
5. Every issued result gets private attention columns and a copy of the
   final recurrent state. Clearing the store cannot invalidate issued
   results. CUDA consumers wait on each original writer and register their
   streams with the allocator. For an issued result crossing streams, use
   `PrefixResult.handoff()` and acquire on the consumer stream.

This is a shared resident prefix store. The live decoder still reads its
own contiguous KV. Comparisons add work on writes, including one host
decision per overlapping edge on CUDA. Very small blocks increase the
number of allocations. A policy that already reuses most of the physical
prefix can leave little to deduplicate.

## What changes under pressure?

The [dense](benchmarks/hybrid-sharing-qwen35-3060.json) and
[MoE](benchmarks/hybrid-sharing-qwen35-moe-3060.json) captures use small
random FP32 models, PyTorch 2.5.1+cu121, one host thread and an RTX 3060
Laptop GPU. Each prompt has 1,024 text tokens before the image and five
video frames. Each request pairs a 1,062-position long row with a
three-token text row. Four alternative endings are submitted once, then
repeated in order. The remaining four turns change a timestamp, replace
a frame, visit a second namespace and return to the original prompt.

The roomy store has 3,643,648 bytes. It keeps identical amounts of
logical history in both layouts, with equal decoder calls and no eviction.
The tight store has 567,744 bytes, enough for two private terminal
histories and the short row. Both use LRU and a separate 16,384-byte
feature store. The tests count distinct tensor storage addresses during
the untimed audit. No addresses or prompt data enter the reports.

**Wave B** is the resident decoder payload immediately after four
different endings. **Saved B** is the difference between the logical
edge payload and the actual unique tensor storage at that moment in
that run. When eviction changes the contents of the store, use the
roomy comparison to judge savings at equal work. **Hits** counts full
second-wave requests out of four. Computed tokens and evictions cover
all twelve turns. The last column shows the median total synchronized
prefill time over four trials, alternating layout order.

| Model | Budget | Checkpoints | Layout | Wave B | Saved B | Hits | Computed | Evictions | ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | roomy | terminal | private | 1,126,976 | 0 | 4 | 7,441 | 0 | 1,010.93 |
| Dense | roomy | terminal | shared | 312,896 | 814,080 | 4 | 7,441 | 0 | 1,123.89 |
| Dense | roomy | adaptive | private | 592,000 | 0 | 4 | 4,279 | 0 | 739.09 |
| Dense | roomy | adaptive | shared | 320,640 | 271,360 | 4 | 4,279 | 0 | 798.03 |
| Dense | tight | terminal | private | 567,744 | 0 | 0 | 12,754 | 12 | 1,614.36 |
| Dense | tight | terminal | shared | 312,896 | 814,080 | 4 | 8,506 | 8 | 1,235.28 |
| Dense | tight | adaptive | private | 312,384 | 0 | 3 | 4,307 | 12 | 789.54 |
| Dense | tight | adaptive | shared | 320,640 | 271,360 | 4 | 4,302 | 11 | 827.68 |
| MoE | roomy | terminal | private | 1,126,976 | 0 | 4 | 7,441 | 0 | 1,440.58 |
| MoE | roomy | terminal | shared | 322,112 | 804,864 | 4 | 7,441 | 0 | 1,557.61 |
| MoE | roomy | adaptive | private | 592,000 | 0 | 4 | 4,279 | 0 | 1,009.99 |
| MoE | roomy | adaptive | shared | 329,088 | 262,912 | 4 | 4,279 | 0 | 1,085.54 |
| MoE | tight | terminal | private | 567,744 | 0 | 0 | 12,754 | 12 | 2,287.05 |
| MoE | tight | terminal | shared | 322,112 | 804,864 | 4 | 8,506 | 8 | 1,682.55 |
| MoE | tight | adaptive | private | 312,384 | 0 | 3 | 4,307 | 12 | 1,126.84 |
| MoE | tight | adaptive | shared | 329,088 | 262,912 | 4 | 4,302 | 11 | 1,139.94 |

With terminal checkpoints and equal logical histories, sharing reduced
the first-wave footprint by **72.2%** for dense and **71.4%** for MoE.
The MoE trace had 23 unequal candidate pairs among 362 comparisons.
All 23 were rejected for those pairs. Exact matching preserves the
original answer even if a different candidate variant is reusable.

Under pressure, the terminal policy recovered all four repeated requests
with sharing, compared with zero full hits on private edges. Total prefill
time fell by 23.5% for dense and 26.4% for MoE. With ample
space, the comparison overhead increased elapsed time for both models.
Adaptive placement with private edges was fastest on both models in these runs.
Use the same prompts and budget when comparing layouts on another system.
These numbers exclude model weights, temporary allocations, allocator
reserves and issued snapshots from the resident byte counts. They do
not measure an official checkpoint or production latency.

## Reproduce the measurements

Run each command separately on an idle GPU. The CLI requires a new
output file. Its independent eager oracle uses quadratic attention.

```bash
coai-bench hybrid-sharing --family qwen3_5 --device cuda --length 1024 --seed 711 --answers 4 --repeats 4 --max-prefill-tokens 256 --max-feature-bytes 16384 --output dense.json
coai-bench hybrid-sharing --family qwen3_5_moe --device cuda --length 1024 --seed 711 --answers 4 --repeats 4 --max-prefill-tokens 256 --max-feature-bytes 16384 --output moe.json
```

The [report tests](../tests/docs/test_hybrid_sharing_reports.py)
reconstruct the table from per-turn counters and individual timings.
The [ownership tests](../tests/generation/test_hybrid_sharing.py) include
allocation failures, updates to model weights, per-tenant limits, all four
eviction policies and CUDA handoff. The
[Transformers comparisons](../tests/reference/test_qwen35_retained_parity.py)
check both model families against independent histories from version
5.5.4, including new tokens after clearing the store.

The implementation draws on [PagedAttention](https://arxiv.org/abs/2309.06180),
[vLLM prefix keys](https://docs.vllm.ai/en/stable/design/prefix_caching/)
and [hybrid cache management](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/).
CoAI's per-block numerical comparison, page ownership and test workload
are local implementations.
