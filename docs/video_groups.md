# How much video can an edited prompt reuse?

An unchanged picture may move in time while its projected features stay valid.
Its decoder keys can depend on every earlier token. Use this replay to measure
both kinds of reuse and catch stale positional or recurrent state.

```bash
coai-bench video-groups --family llava_next_video
coai-bench video-groups --family qwen3_vl
coai-bench video-groups --family qwen3_5 --hybrid-policy adaptive
coai-bench video-groups --family qwen3_5_moe --device cuda --output report.json
```

Each command uses one tiny random FP32 model with two independent prefix stores.
The default seed is 319. The prefix tree can retain 16 MiB of tensors and the
visual projection LRU can retain 1 MiB. Set `--max-feature-bytes 0` to disable
independent projections. `--max-bytes` controls decoder storage. A tiny budget
can prevent all retention without changing the correctness checks.

## Two different temporal boundaries

- [LLaVA-NeXT-Video](llava_next_video.md) attends within each CLIP frame.
  Pooling reduces the spatial lattice before projection. Moving a frame to a new
  position preserves its visual features. The trace puts tokenized time metadata
  in a text header before a contiguous clip. The architecture has no native
  timestamp axis.
- [Qwen3-VL](qwen3_media_cache.md) and both [Qwen3.5](hybrid_prefix.md)
  decoders wrap each temporal group separately, with tokenized timestamps
  between wrappers. The default fixtures convolve two frames at a time.
  Shifting a window by one frame changes every pair, even if all individual
  frames appeared earlier. An odd tail repeats the final frame before hashing.

`video_granularity="clip"` keeps each video atomic. In `"group"` mode, a
validated prompt can branch after each complete group. The prefix tree follows
the text, image and video edges in order. A projection key covers processed
pixels, their dtype, geometry and modality within one namespace and model
revision. It excludes text. The cache retains final features and any required
DeepStack residuals. Call `clear()` after changing untracked external behavior.

## What the replay verifies

The eleven requests include an exact repeat, two label edits, a single changed
frame, a swap, repeated groups, two sliding windows, a trimmed tail and a
rollback. Both layouts receive the same inputs. A forward hook counts actual
encoder batches, groups and patch rows, excluding oracle calls. The decoder
counter measures prefill tokens including any checkpoint replay. The answer
uses fixed token IDs 7, 5 and 3. For every request the harness recomputes
the entire prompt from raw frames after zero, one, two and three answer tokens.
It checks logits, visible slots, the next rotary coordinate, every layer's K/V
and all recurrent or convolution state. Float tolerances are 1e-5 absolute
and 3e-5 relative. Any mismatch aborts before a report is saved.

## Precision during partial hits

A cache hit changes the number of frames sent to the tower. On the RTX
3060 Laptop, cuDNN's default TF32 convolution policy produced a maximum
absolute difference of 1.49e-4 for identical FP32 input patches in batches
of four and ten. The shared LLaVA patch projection and the optional learned
video pool now use non-overlapping windows and a linear map on CUDA FP32.
They follow the caller's matmul policy and preserve Conv2d weight shapes.
The CPU, autocast and lower-precision paths retain ordinary convolution.
The [projection tests](../tests/generation/test_llava_video_prefix.py)
cover both gradients and the original mixed clip replay. See the
[PyTorch precision controls](https://docs.pytorch.org/docs/stable/notes/cuda.html).

## Recorded work on an RTX 3060 Laptop GPU

[Download the six reports](benchmarks/video-groups-3060.json) or inspect the
[replay implementation](../src/coai/harness/vlm/video_groups.py). The arrow in
each cell compares whole clips with temporal groups. The final column includes
stored keys, values, hidden vectors and recurrent checkpoints. The projection
LRU has its own budget and is reported separately in the JSON.

| Model and checkpoint policy | Encoded groups | Vision calls | Decoder tokens | Decoder bytes at end |
| --- | ---: | ---: | ---: | ---: |
| LLaVA-NeXT-Video | 55 → 11 | 7 → 3 | 323 → 243 | 85,888 → 70,784 |
| Qwen3-VL | 28 → 11 | 7 → 5 | 343 → 254 | 268,800 → 209,408 |
| Qwen3.5 dense or MoE, all | 28 → 11 | 7 → 11 | 343 → 254 | 250,432 → 498,688 |
| Qwen3.5 dense or MoE, adaptive | 28 → 11 | 7 → 5 | 346 → 297 | 166,016 → 184,448 |

The four families have different units of encoder work. Compare layouts within
each row. Across the recorded runs the largest absolute differences were below
6e-7 for logits, 6.3e-6 for attention state and 6.2e-7 for recurrent state.

Saving every hybrid state creates more snapshots and more small vision calls.
In group mode, adaptive checkpointing replays 43 decoder tokens to save
314,240 bytes of retained state on either Qwen3.5 fixture. Work counts and
retained tensor sizes do not establish a speedup or peak memory savings.
The experiment covers a controlled edit trace with normalized inputs and
fixed answers. It does not assess video comprehension.
