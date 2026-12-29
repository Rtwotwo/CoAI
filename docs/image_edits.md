# Live Llama 4 image edits

[Live adapter](live.md) · [Two-session example](../examples/image_edits.py) · [Replay source](../src/coai/harness/vlm/image_edits.py) · [Measured samples](benchmarks/llama4-image-edits-3060.json)

## Run without downloading weights

```sh
coai-bench live --family llama4 --local-edits --repeats 1
coai-bench image-edits --repeats 1
coai-bench image-edits --device cuda --expert-backend cuda --repeats 5 --output cuda.json
```

The first command replaces a corner of a square image during generation.
The two-session test uses a wide image with two detail tiles and an overview.
Use a new path for each JSON report. On CPU the CUDA memory field is null.

```python
from coai.harness import benchmark_image_edits

report = benchmark_image_edits(repeats=1)
for name, policy in report["policies"].items():
    trace = policy["trace"]
    print(name, trace["replay_tokens"], policy["median_ms"])
    assert trace["stale_prefills"] == trace["stale_steps"] == 1
    assert trace["visible_tokens"] == 19
```

## What constitutes a correct replay

1. Session A starts a response. Its first token is delivered before B starts.
2. B sends an identical image under a separate namespace. A hook submits two
   new frames inside the vision call. Only the latest can produce output.
   The superseded request may populate B's cache. It cannot read A's entries.
3. The right detail tile changes. The left tile still has matching decoder
   KV. Refreshing its projection's recency keeps it resident alongside the
   two new projections. This refresh does not count as a projection hit.
4. Five masked columns are added on the left. The decoder must recompute
   every visible position. The vision tower can skip all three tiles.
   A second hook changes the prompt during the next text projection. The
   in-flight token must disappear and the earlier visible token stays in history.
5. Two unrelated frames consume capacity. A finishes from its issued KV
   snapshot and then asks the original question again.

All three policies use the same total tensor budget. Private stores split
the budget in half. The shared LRU isolates lookups but allows either
session to occupy all available capacity. The capped store also limits
each namespace to one prompt's worth of KV and three projections. Limits
apply to resident payloads, excluding issued snapshots and temporary buffers.

The eager oracle rebuilds the raw prompt with the emitted text appended.
It compares each vocabulary distribution, physical mask, position cursor,
and every visible key and value plane. A run includes 21 boundaries and
168 plane comparisons per policy, including the superseded prefill and
discarded decode step. The greedy check excludes all six visual markers.
Changing the policy must preserve the delivered stream. The tests also
inject a corrupted value plane and a leaked stale token.

## Reproduce the CUDA comparison

```sh
python examples/image_edits.py --device cuda --repeats 5 --output local-edits.json
```

The [recorded trace](benchmarks/llama4-image-edits-3060.json) used a
GeForce RTX 3060 Laptop GPU, PyTorch 2.5.1+cu121 and random FP32 weights.
The decoder has four layers and sixteen experts per layer. A short NoPE
temperature interval exercises position boundaries. Each backend runs
an untimed numerical audit before five timed repetitions. Policy order
rotates within each backend. The example runs eager first.

| Retention policy | Eager median (ms) | CUDA expert median (ms) | Highest incremental allocation (bytes) | A replayed tokens |
| --- | ---: | ---: | ---: | ---: |
| Private | 2,044.13 | 1,683.09 | 1,180,160 | 22 |
| Shared LRU | 2,217.15 | 1,919.65 | 1,179,648 | 0 |
| Shared with caps | 2,022.65 | 1,604.40 | 1,180,160 | 22 |

Timing starts before store creation and ends after session teardown and
device synchronization. It includes image preprocessing, cancelled work,
scheduler hooks and all output steps. It excludes model loading, kernel
compilation, capacity calibration and reference comparisons. The peak
increment subtracts the initial PyTorch allocation on the selected GPU.
The benchmark resets peak counters, so use a dedicated process.

The two sessions are interleaved deterministically on one inference thread.
These figures describe this local trace only. They do not establish service
throughput, latency percentiles, large checkpoint performance or behavior
under concurrent GPU kernels. See [CUDA expert decoding](llama4_text.md)
for the precise dispatch conditions and [session pressure](session_pressure.md)
for a video replay that submits changes from a second thread.
