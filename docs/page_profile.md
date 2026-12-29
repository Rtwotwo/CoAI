# Profiling private page tables

The [profiler](../src/coai/harness/kv/page_profile.py) compares two metadata
policies for the same [paged KV arena](branch_pages.md). Both use one
prepared visual prompt, the same teacher-forced IDs and the same page budget.
Run from the checkout with `src` on `PYTHONPATH`.

```powershell
python -m coai.harness.kv.page_profile --text-length 5 --requests 2 --history 4 --steps 2 --page-size 2 --max-pages 8 --warmup 0 --repeats 2
python -m coai.harness.kv.page_profile --family qwen2_5_vl --text-length 5 --history 31 --page-size 2 --steps 8 --repeats 4 --output profile.json
```

The API is `coai.harness.kv.page_profile.benchmark_page_profile(**options)`.
Options and defaults match [branch_pages](../src/coai/harness/kv/branch_pages.py).
Use `--help` for the available families. The default runs PyTorch on CPU.
Use `--device cuda` for PyTorch on GPU and add `--decode-backend cuda` for
CUDA shared decode. `--output` saves the printed JSON to a new file.

## Select the storage policy

[Run the PaliGemma example](../examples/paligemma_branches.py) to see a
multi-owner fork after an exact packed prefix hit. In the Auto API both
PaliGemma decoders use `paligemma`. The CLI label `paligemma2` selects
a Gemma 2 language stack with the default global visibility.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.harness import MultimodalHarness
from coai.nn.page_metadata import profile_page_tables

cfg = AutoConfig.for_model("paligemma", text_config={"model_type": "gemma2"})
model = AutoModelForImageTextToText.from_config(cfg).eval()
h = MultimodalHarness(model)
prompt = PaliGemmaProcessor(cfg)([[3, 7]], [torch.randn(3, 16, 16)])
prefix = h.prepare(prompt)
root = h.fork(prefix, torch.arange(5, 52)[None], page_size=4, max_pages=20,
              table_mode="incremental")
with profile_page_tables() as profile:
    answers = h.advance(root, torch.tensor([[11], [13]]), parents=[0, 0])
assert profile["reused_ids"] > 0 and answers.table_bytes > 0
assert not answers.materialize(model, 1).prefix[0, prefix.cache.length:].any()
```

A published batch holds an int32 matrix with one row per child. Each
logical layer occupies a slice with two header fields and enough room for
its longest live page list. Reordering or repeating parents gathers their
rows once across layers. The [CUDA update](../src/coai/ops/cuda/shared_decode.cu)
assigns one warp to each child and layer. It copies surviving page IDs
from the parent matrix and writes the new headers, tail IDs and padding
into a separate allocation. Publication never overwrites the rollback
point. The portable path applies the same commands with tensor copies.

## What changes between the two runs

- `rebuild` encodes the selected parents' full table for each logical layer
  at each advance. The batch retains no table between advances.
- `incremental` publishes a table at the fork. Each advance selects parents,
  appends KV and publishes a new table, **including after the final token**.
  The [encoder](../src/coai/nn/page_metadata.py) can reuse surviving page
  IDs. If the commands and changed IDs would cost at least as many bytes as
  a full upload, it sends the full matrix.

In the first example the parent lists are `[0, 0]` then `[0]`. Each child
needs only three page IDs per layer, so a patch would cost more than a
full upload. Expect zero reused IDs and zero patch time. Rebuild encodes
seven IDs per layer (two, two, then three). Incremental encodes nine
(three per child, including the last update). The initial fork is excluded.

The second example exercises reuse over eight steps with 8, 8, 6, 6, 3, 3,
2 and 2 active rows. The 38 new tokens follow the same schedule as the
[video benchmark](branch_pages.md#eight-decode-steps-after-a-video-prompt).
Changing the page size changes the number of IDs and the cost of sharing
a partially filled tail.

## Reading the JSON

Before warmup, both policies replay the fork and every advance. The check
covers lengths, logits, key masks, next positions, every layer's keys and
values, page counts, copied bytes and new KV writes. It includes each
child's last prediction before removal. Floating-point comparisons use
`atol=2e-5` and `rtol=3e-5`. Any mismatch stops the run.

- **Latency** comes from `timings.<mode>.milliseconds` and `median_ms`.
  Each sample covers all advances from a fresh fork. Preparation, initial
  table construction, compilation during validation and warmup are excluded.
  CUDA synchronizes at sample boundaries. `trial_order` alternates the first
  policy each round. Use an even repeat count to balance the order.
- **Diagnostics** come from a separate set of replays in the same order.
  `profiles.<mode>.phases` gives raw milliseconds and medians for `encode`,
  `transfer`, `patch`, `select`, `attention` and `append`, summed over all
  advances and logical layers per replay. Extra synchronization changes
  execution time. Do not add these medians or subtract them from latency.
- **Traffic** in `profiles.<mode>` is for one replay. `encoded_bytes` and
  `transfers` count metadata payloads, including selection indices when
  needed. CPU reports equivalent payloads without a device copy.
  `encoded_ids` and `reused_ids` count physical page IDs sent and inherited.
- **Storage** in `table_bytes.<mode>` gives the resident table at `fork`
  and after each of the `advances`. These snapshots are separate from
  `pages.reserved_bytes` and the KV traffic in `kv_bytes`. CUDA
  `incremental_peak_bytes` measures extra allocation above the post-fork
  baseline for either policy. It is `null` on CPU.

## Incremental decoding on an RTX 3060 Laptop GPU

These seeded FP32 trials used PyTorch 2.5.1 with CUDA 12.1, eight requests,
eight steps, 16-token pages and 256-token attention tiles. All rows had
identical logits and KV in both policies. The first two columns count
question tokens and the maximum number of private tokens already present.
Each linked record contains both timing passes and every raw sample.

| Model | Question | History | Rebuild bytes | Incremental bytes | Rebuild ms | Incremental ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-VL](benchmarks/qwen2_5_vl-page-profile-31-3060.json) | 4,096 | 31 | 1,392 | 1,524 | 174.10 | 173.58 |
| [Qwen2.5-VL](benchmarks/qwen2_5_vl-page-profile-255-3060.json) | 4,096 | 255 | 5,648 | 1,996 | 262.68 | 263.05 |
| [Qwen2.5-VL](benchmarks/qwen2_5_vl-page-profile-1023-3060.json) | 4,096 | 1,023 | 20,240 | 1,996 | 223.27 | 237.18 |
| [PaliGemma 2](benchmarks/paligemma2-page-profile-255-3060.json) | 1,024 | 255 | 8,472 | 2,944 | 321.46 | 310.74 |
| [LoopVL](benchmarks/loopvl-page-profile-255-3060.json) | 128 | 255 | 45,184 | 15,268 | 982.09 | 914.61 |

Bytes refer to page metadata payloads across all steps. On the shortest
Qwen run the patch commands would have exceeded the full table. Packing
the next batch into one payload per step, plus gathering reordered rows,
sent more bytes than rebuilding the previous rows. At 1,023 tokens,
incremental updates reused 3,828 IDs and encoded 18. Encoding cost fell,
but patching and row selection added work. Overall latency rose by 6.2%.
The largest additional resident table was 4,288 bytes across two layers.

LoopVL had 16 logical visits. Its metadata transfers fell from 128 to 11,
eight table updates and three noncontiguous selections. The paired median
fell by 6.9%. Independent synchronized diagnostics give the following times
in milliseconds across the eight steps.

| LoopVL policy | Host encoding | Transfer | Patch | Row selection | Attention | KV append |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rebuild | 24.57 | 19.81 | 0 | 0 | 167.60 | 79.29 |
| Incremental | 5.88 | 1.55 | 3.44 | 1.20 | 151.97 | 77.26 |

Compare policies within each row. The controls vary across runs. These
tiny random models do not establish a crossover or a speedup on trained
checkpoints. Compact KV is still the default and paged KV still rebuilds
tables unless the caller opts in.

```powershell
$common = @("--device", "cuda", "--decode-backend", "cuda", "--requests", "8", "--steps", "8", "--page-size", "16", "--tile-size", "256", "--warmup", "2", "--repeats", "6", "--seed", "142")
foreach ($n in 31, 255) {
    coai-bench page-profile @common --family qwen2_5_vl --text-length 4096 --history $n
}
coai-bench page-profile @common --family qwen2_5_vl --text-length 4096 --history 1023 --max-pages 326
coai-bench page-profile @common --family paligemma2 --text-length 1024 --history 255
coai-bench page-profile @common --family loopvl --text-length 128 --history 255
```
