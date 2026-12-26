# Compact and paged private KV

The [benchmark](../src/coai/harness/branch_pages.py) compares two ways to
retain the private text of [shared branches](branches.md) over one visual
prompt. Both use the same seeded model, prompt, token IDs and parent indices.
Run from the checkout with `src` on `PYTHONPATH`.

```powershell
python -m coai.harness.branch_pages --family qwen3_vl --text-length 5 --requests 3 --history 5 --steps 2 --page-size 2 --warmup 0 --repeats 2
```

The [synthetic workload](../src/coai/harness/branch_benchmark.py) supports
`qwen2_5_vl`, `qwen3_vl`, `gemma3`, `loopvl`, `idefics3`, `paligemma`
and `paligemma2`. The default
backend is `torch` on CPU. Use `--device cuda` for PyTorch on GPU or add
`--decode-backend cuda` to run both paths with CUDA shared decode.
`--output run.json` saves the printed JSON and refuses to overwrite a file.

## Keep a rollback point

Run [the video example](../examples/paged_branches.py) with
`python examples/paged_branches.py`. To try the same storage on an image
prompt, use the ordinary Auto and Harness interfaces.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.harness import MultimodalHarness

cfg = AutoConfig.for_model("qwen3_vl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
h = MultimodalHarness(model, chunk_size=2)
prompt = Qwen3VLProcessor(cfg)([[[1], torch.randn(3, 16, 24), [7]]])
prefix = h.prepare(prompt)
root = h.fork(prefix, torch.tensor([[9, 10, 11, 12, 13]]), page_size=4, max_pages=8)
plan = root.plan_advance([1, 1], parents=[0, 0])
assert plan.fits and set(plan.required) == {3}
two = h.advance(root, torch.tensor([[14], [15]]), parents=[0, 0])
assert two.page_stats.copied_bytes == root.private_kv_bytes // 5
answer = h.generate_branches(two, [2, 3], eos_token_id=[])
assert answer.lengths.tolist() == [2, 3]
del two
retry = h.advance(root, torch.tensor([[16]]))
assert retry.page_stats.copied_bytes == 0
```

The [arena](../src/coai/nn/branch_pages.py) implements the block sharing
principle from [PagedAttention](https://arxiv.org/abs/2309.06180) for
private answers. The prepared image or video prompt stays in the model's
own cache. Each logical layer owns separate token-major key and value
buffers, preserving FP32 rotary keys with reduced-precision values.

The example starts with four tokens on one page and a fifth token on the
next. The first child can write after that fifth token. Its sibling must
write a different sixth token, so it copies just the fifth token to a
third page. Keeping `root` preserves the five-token view. Dropping the
children makes the sixth slot writable again. No decoder replay is needed.

- Set both options on `fork` or on `generate_branches` with a fresh
  prefix. Omit both to keep compact storage. An existing batch carries
  its own policy. A one-token local window reserves no private pages.
- `plan_advance` takes the **new** valid lengths and current parent
  indices. `live` includes older snapshots. `additional` counts newly
  required slots. `required` gives their sum at each layer while old and
  new batches coexist. A plan does not reserve capacity or check model
  limits. Recompute after retaining or releasing other branches.
- If the arena fills, the update raises `MemoryError` and returns every
  speculative lease. Drop unused snapshots or retry a smaller set of
  children. To change capacity, fork again from the prepared prompt.
- Keep one arena on one host thread and CUDA stream. Hold a batch by
  reference to keep a snapshot. Use `materialize(model, row)` for an
  independent model cache. Live leases are process-local.
- The [PyTorch path](../src/coai/nn/attention/autoregressive/shared.py)
  gathers one tile at a time. For a single new token,
  [CUDA](../src/coai/kernels/cuda/shared_decode.cu) reads through the
  page table directly. Its host still builds integer metadata on each
  call. Both paths keep logical positions independent of local eviction.

Use [incremental page tables](page_profile.md) to keep one table per
batch on the same device. This is independent of KV sharing. It changes
the way page addresses reach attention. Paged branches still use the
rebuild policy by default.

## What is timed

`--history` and `--steps` set the longest private history and continuation.
The workload splits shorter valid suffixes proportionally, rounding up the
history. Each fork consumes that history in one call. The first advance
gives two children different token streams from parent 0. The second child
stops by the midpoint. Later parent indices refer to the previous active
batch. Use at least two requests and two steps.

In the example, the fork lengths are `[5, 5, 3]`. Advances use parents
`[0, 0, 2]` then `[0]`. All four new tokens are teacher-forced. The second
child copies one old token from a partially filled page per layer. Changing
`--history` to 4 puts parent 0 on a page boundary.

Before warmup, the benchmark checks logits, key masks, positions and every
materialized layer's keys and values for every row at the fork and after
each advance, including rows about to stop. Floating-point comparisons use
`atol=2e-5` and `rtol=3e-5`. A mismatch aborts timing.

Each sample starts from a fresh fork. Times cover the complete sequence of
advances, including attention, output projection and cache updates. Prompt
preparation, token selection, compilation during verification, fork, arena
setup and validation are outside timing. CUDA synchronizes at sample
boundaries. `trial_order` alternates which path goes first. `timings` gives
raw milliseconds and medians. Use even repeat counts to balance the order.

## Reading the counters

All per-step lists cover advances only. Totals cover one replay.

- `kv_bytes.prompt` counts the shared prompt once. `fork_private` and
  `private` count logical private projections at the fork and after each
  advance. Repeated parents count once per child. The compact packs store
  this many bytes after each step.
- `kv_bytes.written` counts retained new projections. `copied.compact`
  subtracts these from the resulting logical private bytes after eviction.
  `copied.paged` counts old projections copied by the arena during that
  advance. `total_copied` and `total_written` exclude attention reads,
  materialization and temporary buffers.
- `pages.batch_pages` and `pages.batch_bytes` count unique physical pages
  referenced by the current batch, including unused slots. `live_pages`
  includes all reachable snapshots in the same arena. The replay drops
  earlier snapshots before sampling these counters. Counts sum over
  logical layers, including LoopVL's repeated visits.
- `pages.reserved_bytes` counts the whole arena. `--max-pages` limits each
  layer separately. The default allows two complete batches to overlap,
  with `2 * requests * ceil((history + steps) / page_size)` pages per layer.
- `timings.*.incremental_peak_bytes` measures the largest extra PyTorch
  CUDA allocation above each sample's post-fork baseline. The paged baseline
  already includes the arena. This field is `null` on CPU.

Lower copy traffic can coexist with a larger reservation or a slower decode.
These small random models measure implementation costs for the chosen shape.

## Eight decode steps after a video prompt

These are synthetic FP32 Qwen2.5-VL measurements on an RTX 3060 Laptop GPU
with PyTorch 2.5.1 and CUDA 12.1. One image, one video and 4,096 question
tokens give 4,115 prompt slots. Both paths use the same single-token CUDA
attention backend. Each sequence advances 38 tokens across eight steps
with 8, 8, 6, 6, 3, 3, 2 and 2 live children. The links contain raw samples.

| Longest history | Old bytes copied, compact | Old bytes copied, paged | Arena MiB | Compact ms | Paged ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [31](benchmarks/qwen2_5_vl-pages-31-3060.json) | 519,680 | 7,680 | 0.375 | 132.62 | 115.92 |
| [255](benchmarks/qwen2_5_vl-pages-255-3060.json) | 3,902,976 | 7,680 | 2.125 | 133.13 | 129.84 |
| [1,023](benchmarks/qwen2_5_vl-pages-1023-3060.json) | 15,502,848 | 7,680 | 8.125 | 150.56 | 136.64 |
| [1,023 with 326 pages](benchmarks/qwen2_5_vl-pages-1023-tight-3060.json) | 15,502,848 | 7,680 | 2.547 | 150.86 | 128.87 |

Each trial wrote 19,456 new KV bytes. The three longest rows end one
token short of a page boundary in their respective trials. The duplicate
parent forces a single tail copy of 15 tokens times 512 bytes across all
layers. Subsequent steps reuse free slots. The reported maximum absolute
logit and KV differences were zero in all four trials.

The longest fork used 320 pages per layer. The first advance needed six
additional slots while the original batch was still live. With 325 slots
the update failed and rolled back. With 326 it completed all eight steps.
The 326-page run reserved 2,670,592 bytes and allocated up to 1,067,520
extra bytes during decode. Its compact control retained 2,620,416 private
bytes at the fork and allocated up to 2,910,208 extra bytes. The shared
prompt is common to both. Incremental allocations alone understate the
cost of overprovisioning. Timings vary across rounds, so these observations
do not predict speed for larger models or arbitrary schedules.

```powershell
foreach ($historyLength in 31, 255, 1023) {
    coai-bench branch-pages --family qwen2_5_vl --device cuda --decode-backend cuda --history $historyLength --steps 8 --page-size 16 --tile-size 256 --requests 8 --text-length 4096 --warmup 2 --repeats 6 --seed 142
}
coai-bench branch-pages --family qwen2_5_vl --device cuda --decode-backend cuda --history 1023 --steps 8 --page-size 16 --max-pages 326 --tile-size 256 --requests 8 --text-length 4096 --warmup 2 --repeats 6 --seed 142
```
