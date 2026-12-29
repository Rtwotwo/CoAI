# How much of a video prompt survives another session's burst?

The benchmark runs two [Skydive](https://openai.com/index/meet-skydive/)
sessions on one tiny native FP32 model. Each session has a separate
`LocalStreamAdapter` and cache namespace. Both use the same physical
`MultimodalPrefixCache`. The replay compares global LRU with uniform
per-namespace ceilings under identical global byte limits.

```bash
coai-bench session-pressure --family qwen3_vl --device cpu --output pressure.json
coai-bench session-pressure --family llava_next_video --tag llava-local
coai-bench session-pressure --family qwen3_5
coai-bench session-pressure --family qwen3_5_moe --device cuda --output moe.json
```

With the package on the Python path, `python examples/session_pressure.py`
and `python -m coai.harness.kv.session_pressure` accept the same arguments.
The defaults are `qwen3_vl`, CPU, `--seed 551` and `--tag session-pressure`.
The tag labels a run in the JSON. The benchmark prints the report to stdout.
`--output` also writes it to a UTF-8 file. The model uses random weights
and synthetic clips. It runs offline without a tokenizer or checkpoint.

## What happens during the burst

1. A submits `anchor` and consumes one token. Its response stays open.
   B starts `old` with identical text, time labels and first two frames.
   The other frames differ. B must start cold in its own namespace.
2. A forward pre-hook stops B inside the vision tower on a worker thread.
   The producer submits `pending`, then `latest`, before releasing the worker.
   Events order these operations. Timeouts only guard against a stalled run.
   The old prefill finishes and contributes cache entries and measured work.
   It must emit only a cancellation. The pending clip must never start.
3. B answers `latest`, which changes just the last frame of `old`. It then
   answers `retime`, which changes the last timestamp ID from 13 to 14
   without changing pixels, followed by three distinct clips. Both the
   decoder and projection stores must evict entries during the burst.
4. The benchmark samples both namespaces before A resumes. A finishes its
   three remaining tokens from private decode state. A then submits the
   original pixels and timestamps as `replay`. The number of matched
   prompt tokens on this new request measures shared prefix retention.

The harness uses a fixed synthetic capture time of zero for both sessions.
The model receives timestamp IDs `10, 11, 12, 13` except for the edit above.
[LLaVA-NeXT-Video](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py)
uses a contiguous clip, so the trace puts these IDs in a text header and
counts individual frames. [Qwen3-VL](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py),
[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B) and
[Qwen3.5 MoE](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) interleave labels
with temporal patches. Each tiny Qwen fixture groups two frames per patch.

Each response emits four greedy tokens with early stopping disabled.
The benchmark checks the frame key, capture time, response ID and version
at delivery. It recomputes every next-token argmax with a fresh uncached
`model.prefill` on the expected clip, its text and the already verified
answer. Media placeholder IDs are suppressed. Committed token history
must match the checked outputs. A mismatch fails the run.

## Reading the JSON

A disposable store measures the live tensor payload of one complete A
prompt in `single_prompt`. Each policy starts with an empty store, a text
block size of four and group-level video reuse. Both global limits are
exactly twice their respective measured sizes. In `policies.lru` both
namespace limits are null. In `policies.namespace` each namespace can
retain up to one prompt's decoder bytes and one prompt's projection bytes.
Tiles are disabled. These limits cover resident tensors, including recurrent
checkpoints where applicable. Model weights, private snapshots, temporary
allocations and Python metadata fall outside the limits.

| Field inside a policy | Interpretation |
| --- | --- |
| `budgets` | The global and per-namespace byte limits supplied to the store. |
| `before_replay.A`, `before_replay.B` | Live payloads after B's burst, before any replay can refill A. |
| `retained_tokens` / `prompt_tokens` | Decoder prefix matched by A's replay and its full prompt length. |
| `burst_evictions` | Cumulative decoder block and projection eviction counts up to the snapshot. |
| `kv`, `features` | Final store counters including A's replay. |
| `sessions.A.requests`, `sessions.B.requests` | Prefills in session order with frame tags, work and checked token IDs. |
| `totals` | Work across both adapters, including the stale prefill and excluding calibration and reference passes. |

`computed_tokens` counts prompt positions evaluated on cache misses.
`decode_tokens` counts generated tokens fed back to the decoder. The first
output uses prefill logits, so each four-token answer needs three decode
inputs. A tower hook counts `vision_calls` and physical `encoded_groups`.
A call can encode multiple groups. A decoder hit can skip a projection
lookup entirely. See the [group replay](video_groups.md),
[SGLang prefix tree](https://arxiv.org/abs/2312.07104) and
[vLLM prefix cache design](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## Example CPU run

The [RTX 3060 Laptop replay](benchmarks/session-pressure-3060.json) repeats
all four cases on CUDA with the same counts as the CPU table below. The
report contains both policy traces, including per-session token IDs,
cancellations, cache eviction counts and retained bytes. All 224 visible
tokens across the eight CUDA runs matched independent full forwards.

With seed 551, the following measurements used the tiny configurations.
Each pair lists global LRU first and namespace ceilings second.
Each policy verified 28 visible tokens.

| Family | Global decoder bytes | Global projection bytes | A matched tokens | Prompt positions computed | Groups encoded |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llava_next_video` | 23,296 | 8,192 | 0 / 40 | 264 / 226 | 49 / 42 |
| `qwen3_vl` | 53,760 | 24,576 | 0 / 32 | 200 / 168 | 25 / 21 |
| `qwen3_5` | 155,776 | 8,192 | 0 / 32 | 200 / 168 | 25 / 21 |
| `qwen3_5_moe` | 155,776 | 8,192 | 0 / 32 | 200 / 168 | 25 / 21 |

In this run, ceilings preserved A's complete prompt. They also restricted
B's working set. On LLaVA's `retime` request, B reused eight projections
under global LRU and seven with ceilings, encoding one frame again.
A ceiling reserves no capacity. A different mix of sessions can still
trigger global evictions. This deterministic schedule measures reuse and
work counts. It provides no latency, throughput or model-quality estimate.
