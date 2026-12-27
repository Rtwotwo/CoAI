# Bound replay after edits to a video prompt

A cached video answer can disappear when a three-token neighbor needs
its own recurrent state. Under a 46,000-byte cap, the former per-row
decision kept just 64 of 102 video prompt tokens available on repeat.
The batch-aware schedule below keeps all 102 and the three text tokens.
This example uses the tiny default models and needs no downloaded weights.

[Run the example](../examples/bounded_replay.py) ·
[Read the planner](../src/coai/generation/prefix/checkpoint_plan.py) ·
[See the four original policies](hybrid_pressure.md)

[Share attention storage](hybrid_sharing.md) when several different
recurrent endpoints retain identical KV blocks.

```bash
python examples/bounded_replay.py
python examples/bounded_replay.py --family qwen3_5_moe
```

## Pick a replay limit

```python
from coai.generation import plan_hybrid_checkpoints

lengths = [16] * 8
strict = plan_hybrid_checkpoints(lengths, max_replay_tokens=16)
limited = plan_hybrid_checkpoints(lengths, max_replay_tokens=16, max_checkpoints=2)
assert strict.tokens == (32, 64, 96, 128)
assert limited.tokens == (64, 128)
assert limited.relaxed and limited.worst_replay_tokens == 48
```

A branch sharing the first 48 tokens of the strict example restores at
32 and replays 16. At 64 it restores directly. Each interval ends on
the first block whose inclusion would exceed the allowed replay count.
Moving a checkpoint earlier cannot help any later endpoint, so this
greedy schedule minimizes checkpoint count at a fixed bound. When the
number of affordable snapshots is known, binary search finds the
smallest relaxation that covers the full suffix. The
[exhaustive tests](../tests/generation/test_checkpoint_plan.py) compare
this result with every internal-boundary subset for short irregular paths.

The unit is an expanded, visible decoder token. A whole image, clip or
temporal group stays intact. The block that changes and all following
tokens require new work. They do not count as replay. A cold miss can
therefore have zero replay while still being the most expensive request.

## Use a shared store

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Video

config = AutoConfig.for_model("qwen3_5_moe")
model = AutoModelForImageTextToText.from_config(config).eval()
store = MultimodalPrefixCache(
    model, block_size=16, max_bytes=46000, max_feature_bytes=16384,
    hybrid_policy="budgeted", max_replay_tokens=16, max_prefill_tokens=32,
    video_granularity="group",
)
engine = QwenVLBatcher(model, prefix_cache=store, max_batch_size=1, max_kv_bytes=1 << 20)
clip = Video(torch.randn(5, 3, 16, 24), [[5], [6], [7]])
rows = [[list(range(32, 96)), torch.randn(3, 16, 24), [32], clip, [8, 9]], [[0, 2, 3]]]
first = engine.prefill(rows, namespace="video-session")
again = engine.prefill(rows, namespace="video-session")
assert again.matched_tokens == first.plan.lengths == (102, 3)
torch.testing.assert_close(again.logits, first.logits)
print(store.hybrid_info())
```

The [batch scheduler](../src/coai/inference/ragged.py) sends the sum of
visible lengths across every bucket to the store. An independent path
of length L with K snapshots costs L times the attention bytes per
column plus K times the recurrent state and normalized hidden vector.
In this example the columns cost 256 bytes each. The FP32 matrices,
convolution windows and hidden vector cost 7,744 bytes per snapshot.
The two endpoints take 42,368 bytes in total. A third snapshot would
exceed the cap. The same arithmetic applies to the namespace ceiling
when one is configured.

| Policy | Guarantee while resident | Response to insufficient path capacity |
| --- | --- | --- |
| `bounded` | Every complete shared block is at most `max_replay_tokens` from a usable state | Retain the admissible prefix and finish decoding privately |
| `budgeted` | Start with the same target, then minimize the necessary relaxation within each row's allowance | Give each row one terminal where possible, then divide extra states by visible length |

The default policy remains `all`. Both new policies require an explicit
nonnegative integer bound. Use zero for every block in strict mode.
The independent `max_prefill_tokens` option sets the soft execution
chunk limit. A single media block may exceed it. On the first call for
a model revision, the budgeted scheduler uses the first strict segment
to measure actual tensor sizes. If its boundary moves later, decoding
continues from the private result without replaying that segment.

The reservation is a planning decision for an incoming batch. It does
not pin the entire batch against other traffic. Previously saved parents,
overlapping histories and interleaved namespaces can change occupancy.
If a terminal cannot fit even by itself with its ancestors, the store
falls back to retaining a strict prefix. Check `unretained_rows` for
failed endpoint reservations and `relaxed_rows` for wider schedules.
Both are cumulative, like the copy counters. Use separate namespaces
for unrelated callers.

## Fourteen-turn comparison

The [dense report](benchmarks/hybrid-edits-qwen35-3060.json) and
[MoE report](benchmarks/hybrid-edits-qwen35-moe-3060.json) use the same
2,048-token text, a rectangular image, five video frames and a parallel
three-token text request. Positions 1,024, 2,031 and 2,032 change on
different turns, with the last pair straddling a block boundary. The
remaining requests edit a frame, change a timestamp, revisit two private
namespaces or extend an answer.

Each trial starts empty. Four rotations balance policy order. The final
column is the median sum of 14 synchronized prefill calls in milliseconds.
Calls count decoder dispatches. Missing endpoints count rows whose last
snapshot could not be admitted. Replayed tokens are included in computed
tokens. The two byte columns count successful copies of recurrent state
into and out of the shared store.

| Model | Policy | Computed | Replayed | Max replay per turn | Calls | Missing endpoints | Written B | Restored B | ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | terminal | 27,142 | 14,245 | 2,067 | 122 | 0 | 134,784 | 74,880 | 2,847.51 |
| Dense | adaptive | 17,030 | 4,133 | 2,066 | 84 | 0 | 164,736 | 119,808 | 2,117.55 |
| Dense | bounded | 14,645 | 0 | 0 | 118 | 14 | 673,920 | 112,320 | 2,736.14 |
| Dense | budgeted | 16,591 | 3,685 | 496 | 91 | 0 | 299,520 | 112,320 | 2,189.14 |
| MoE | terminal | 27,142 | 14,245 | 2,067 | 122 | 0 | 134,784 | 74,880 | 4,189.07 |
| MoE | adaptive | 17,030 | 4,133 | 2,066 | 84 | 0 | 164,736 | 119,808 | 3,132.13 |
| MoE | bounded | 14,645 | 0 | 0 | 118 | 14 | 673,920 | 112,320 | 4,454.46 |
| MoE | budgeted | 16,591 | 3,685 | 496 | 91 | 0 | 299,520 | 112,320 | 3,322.72 |

The decoder store held 579,584 bytes, with a separate 16,384-byte feature
budget. Strict mode targeted 112 replay tokens. Its early checkpoints
filled the store before the long terminal could fit on every turn. The
first repeat restored 1,792 of 2,086 long-row positions. Budgeted mode
widened the target for 13 rows. It restored all 2,086 positions plus the
three-token neighbor on the first repeat. The largest observed replay
fell from 2,066 tokens with adaptive placement to 496 with budgeting.

Adaptive placement finished fastest on both models in this trace. Strict
mode computed the fewest tokens but wrote 673,920 bytes of recurrent
state and dispatched the decoder 118 times. Compare these costs before
choosing a policy for a different request distribution.

## Interpret the costs

The copy probe runs after all timed replays. It measures allocation and
cloning of one row on a warm device. Each row has three FP32 delta matrices
and three convolution windows totalling 7,488 bytes. The write path chooses
contiguous storage. The restore path duplicates the terminal snapshots.
Values below are microseconds per complete row, with seven samples of
32 copies each and device synchronization around each sample.

| Model | Write µs | Restore µs |
| --- | ---: | ---: |
| Dense | 102.81 | 90.32 |
| MoE | 150.48 | 147.29 |

The probe excludes attention history, padding, feature lookup, scheduling
and work inside the decoder. It measures repeated copies of the same six
tensors. Do not subtract these times from the end-to-end latency.
The traffic counters cover only writes and reads at the shared-store
boundary. The harness also verifies each write count from the change in
resident checkpoints plus evictions, and reads from nonempty row matches.

## Reproduce the run

These measurements used PyTorch 2.5.1+cu121, one host thread and an
RTX 3060 Laptop GPU. Both models have random FP32 weights and four
decoder layers, including three Gated DeltaNet layers. The results cover
a synthetic trace. They cannot predict serving latency for released
checkpoints. The tiny independent eager oracle uses quadratic attention.

Use a new output path for each capture. The CLI will refuse to overwrite
a file. Omitting all three new options keeps the original eight-turn v1
format. Specify `--checkpoint-policies`, `--edit-burst` or
`--max-replay-tokens` to request a v2 report with copy and admission data.
A bounded or budgeted policy requires an explicit replay target.

```bash
coai-bench hybrid-pressure --family qwen3_5 --device cuda --length 2048 --seed 711 --repeats 4 --max-bytes 579584 --max-feature-bytes 16384 --max-prefill-tokens 256 --edit-burst --max-replay-tokens 112 --checkpoint-policies terminal adaptive bounded budgeted --output dense.json
coai-bench hybrid-pressure --family qwen3_5_moe --device cuda --length 2048 --seed 711 --repeats 4 --max-bytes 579584 --max-feature-bytes 16384 --max-prefill-tokens 256 --edit-burst --max-replay-tokens 112 --checkpoint-policies terminal adaptive bounded budgeted --output moe.json
```

The [harness](../src/coai/harness/hybrid_pressure.py) checks all 29,255
expanded input positions per trace through the measured dispatch counts
and independent unpadded histories. The audit compares last-position logits,
positions, visible keys and values, convolution histories and matrices with
absolute and relative tolerances of 0.00003. The final private batch is
paused, forked and resumed after cache churn. The
[Transformers tests](../tests/reference/test_qwen35_retained_parity.py)
separately exercise dense and MoE branches against version 5.5.4 on CPU.
[Report tests](../tests/docs/test_bounded_replay_reports.py) reconstruct
the tables from individual requests.

[Hybrid cache design in vLLM](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)
and [checkpoint placement in SGLang](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx)
provide background on reusable recurrent states. The replay bound,
batch-aware allocation and measurement protocol here belong to CoAI.
