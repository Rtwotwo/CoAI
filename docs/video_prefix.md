# Video prefix edits in SmolVLM and Idefics3

[Harness](../src/coai/harness/vlm/video_prefix.py) · [Example](../examples/video_prefix.py) · [Tests](../tests/harness/test_video_prefix.py)

How much of an ordered video prompt survives a frame edit? This offline
experiment uses the native tiny decoders with seeded random weights,
synthetic normalized frames and a fixed text answer. It measures numerical
agreement and cache work. Visual question answering quality and pretrained
checkpoint performance are outside its scope.

## Run a trace

From a checkout with `src` on `PYTHONPATH`, use one CPU thread for small
runs. The example accepts the same arguments as the benchmark dispatcher.

```sh
python examples/video_prefix.py --family smolvlm --frames 6 --windows 3 --stride 1
python examples/video_prefix.py --family idefics3 --frames 5 --max-bytes 21000 --max-feature-bytes 2048
python -m pytest -q tests/harness/test_video_prefix.py
```

For a longer trace on a CUDA device with BF16 support, run the following
command. Use a different output name for each trial. The CLI prints JSON
and opens the optional output file in exclusive creation mode.

```sh
python examples/video_prefix.py --family smolvlm --device cuda --dtype bfloat16 --position-bucket-policy legacy_fp32 --frames 32 --windows 8 --stride 4 --text-length 1024 --max-bytes 4194304 --max-feature-bytes 131072 --repeats 3 --output smol-video.json
```

The Python entry points are `benchmark_video_prefix(**options)` and
`main(argv=None)` in `coai.harness.vlm.video_prefix`. The dispatcher name is
`coai-bench video-prefix`. Use underscores in Python option names.

| CLI options | Meaning |
| --- | --- |
| `--family`, `--device`, `--dtype` | `smolvlm` or `idefics3`, CPU or CUDA, and `float32`, `float16` or `bfloat16`. Use a dtype supported by the selected device. |
| `--position-bucket-policy`, `--attention-backend` | The nested vision policy defaults to `legacy`. Alternatives are `legacy_fp32`, `clamped` and `clamped_fp32`. Attention defaults to `sdpa` with `eager` available. |
| `--frames`, `--windows`, `--stride` | Frames per clip, number of chronological windows including the first clip, and new frames per slide. Use at least two frames and a positive stride smaller than the clip. |
| `--text-length`, `--answer-length`, `--decode-chunk-size` | Extra header tokens, supervised text tokens, and forced tokens per incremental decode call. The default chunk is one. |
| `--max-tokens`, `--block-size` | Maximum slots per request including the answer, and maximum tokens per text cache edge. Images remain whole. |
| `--max-bytes`, `--max-feature-bytes` | Separate persistent prefix and projection budgets in bytes. Zero disables the projection store. A one-byte prefix budget exercises full bypass. |
| `--seed`, `--repeats` | Model and data seed, and number of measured passes starting from empty stores. The verification pass is excluded. |

## What changes

Each row has a common header followed by pairs of chronological frames.
Four text IDs before each pair encode a marker and its absolute starting
index. A final odd frame is valid. SmolVLM receives TCHW stacks and
Idefics3 receives the same views as individual images. Each image
occupies four physical slots at the tiny default resolution. The question
uses three text IDs. Only the fixed answer contributes training labels.

| Step | Expected behavior when both budgets fit the trace |
| --- | --- |
| `cold`, `exact_repeat` | Encode every frame once, then issue the full cached prefix without querying the projection store. |
| `new_question` | Change only question text and reuse every image KV block. |
| `edit_last`, `edit_first` | Negate the pixels of one frame of the original clip. Reuse contextual KV strictly before the edit. Later unchanged frames can reuse projections. |
| `duplicate_frame` | Replace the first pair with two identical, previously unseen frames. The projection store coalesces the second miss. |
| `swap_frames`, `restore` | Swap the first pair in the original clip, then request the original clip again. Existing projections can survive a reorder. |
| `window_1` onward | Drop the oldest frames, append new samples and advance the timestamps. Overlap permits projection hits. The changed first timestamp prevents reuse of contextual image KV. |

Policies remain fixed throughout each run. Edits use the original clip
as their source. A single prefix tree and feature store serve the entire
sequence, so an older branch may survive intervening requests. Constrained
budgets can evict such branches or admit only the first blocks.

## What the checks establish

1. Independently rebuild the expected input IDs and frame order. Check both
   processor calls, all visibility masks and the exact unshifted training
   labels. Every prompt and image slot must carry `-100`.
2. Compare stored prefill with fresh native prefill from raw pixels. Feed the
   full text answer incrementally on the stored path and as one decode on the
   fresh path. Compare all vocabulary logits, each assigned-token negative
   log likelihood, and the probe following the last answer token. A third
   causal forward consumes the complete sequence with caching disabled.
   Only the answer boundaries and probe pass through its language head.
3. Check the cache owner, length, visibility and rotary cursor at prefill and
   after the last token. Compare every key and value in every layer, including
   the answer positions, in slices of at most 512 slots. Nonfinite values
   or differences above `atol + rtol * abs(reference)` fail the run. Bounds
   are (0.00001, 0.00003) for FP32, (0.003, 0.003) for FP16 and (0.02, 0.02)
   for BF16. The report also counts greedy text changes near ties.
4. Count actual encoder inputs and grouped key/value projection outputs
   with temporary hooks. Remove the hooks before timing. Every timed pass
   checks the same reuse counters, byte residency and prefill logits against
   its own direct control.

These are comparisons within one native model and precision. See the
[SmolVLM](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py)
and [Idefics3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py)
implementations for the upstream image merger and causal language head.
Transformers is unnecessary at runtime.

## Reading the JSON

- **Prefill latency.** Each step records paired wall times in milliseconds,
  alternating which path runs first. CUDA is synchronized at both boundaries.
  The cached path includes hashing, lookup, reconstruction and insertion.
  Packing, decode, verification and model construction are excluded. Summary
  medians use sums of per-step samples from the same pass. Compare the
  distributions before drawing conclusions about throughput.
- **Actual work.** `skipped_kv_projection_bytes` is the difference in K/V
  projection output bytes, cross-checked against matched grouped cache
  slices. The store still issues a complete private snapshot on an exact
  hit. `direct_storage_bytes` and `issued_storage_bytes` count distinct
  backing allocations for keys and values, including packed views once.
  Avoided projection work does not imply a reduction in allocated memory.
- **Occupancy.** The prefix budget covers retained KV and one hidden vector
  per edge. `resident_kv_bytes` subtracts those vectors from the store's
  tensor payload. `peak_resident_bytes` samples prefix plus feature bytes
  after each request. Evictions and bypasses are cumulative. Frame matches,
  hits, misses, coalescing and actual encoder input counts are per request.
  With projection caching off, lookup counters stay zero even on vision work.
- **Workspace.** The harness streams windows, keeps no per-step model tensors
  in JSON, and bounds requests to 4,096 slots by default. Increase
  `--windows` to extend the trace without increasing the per-clip sequence
  length. Increasing `--max-tokens` can increase attention workspace
  quadratically. Cache budgets exclude private snapshots, input tensors,
  temporary workspaces, model weights, Python objects and allocator overhead.

In a one-thread CPU smoke run with PyTorch 2.14.0+cpu, FP32 SmolVLM,
32 frames, four windows, stride four, 1,024 extra header tokens,
`legacy_fp32` buckets and the larger budgets above, 11 requests checked
44 labels. The run encoded 47 frames and skipped 5,646,848 bytes of K/V
projection output. A full prompt snapshot still occupied 624,640 bytes.

## Measured GPU tradeoff

The follow-up [paired storage study](video_storage.md) compares the original
cache, batched hashing and contiguous KV spans in a single controlled run.

[Raw trace](benchmarks/video-prefix-3060.json) on an RTX 3060 Laptop GPU,
PyTorch 2.5.1+cu121 and tiny random models. Use the same flags for Idefics3.

```sh
coai-bench video-prefix --family smolvlm --device cuda --dtype bfloat16 --position-bucket-policy legacy_fp32 --frames 32 --windows 8 --stride 4 --text-length 1024 --max-bytes 4194304 --max-feature-bytes 65536 --repeats 3
```

| Model | Direct trace median | Cached trace median | KV projection bytes avoided |
| --- | ---: | ---: | ---: |
| SmolVLM | 184.60 ms | 407.51 ms | 3,872,000 |
| Idefics3 | 254.36 ms | 445.42 ms | 7,744,000 |

For each family, the store restored 15,125 of 18,300 prompt positions
across 15 requests. All 60 checked answer positions and the final KV
tensors agreed with direct decoding. The cached trace took longer on both
fixtures despite the avoided computation. Measure the cost of lookup,
copying and bookkeeping on your own workload before enabling reuse.
