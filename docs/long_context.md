# Long-context checks for CoAI causal language models

Use the [harness](../src/coai/harness/lm/long_context.py) to check whether a
decoder scores a fixed stream consistently across cache boundaries and how
many bytes it retains as the prefix grows. The default models have **tiny
random weights** and the default IDs are synthetic. Passing these checks
establishes numerical agreement on the supplied inputs. It gives no evidence
of long-range recall, reasoning quality or a trained context limit.

## Run offline

Run the [four-family example](../examples/long_context.py) from a CoAI
installation or a checkout with `src` on the Python path. It prints a small
CPU table. The CLI emits JSON and optionally creates a new file.

```sh
python examples/long_context.py
coai-bench long-context --family qwen3_5_text --lengths 63 64 65 513 2048 --chunk-size 64 --warmup 1 --repeats 3 --output hybrid.json
```

Choose `llama`, [`llama4_text`](llama4.md), `mistral`, `mixtral`, `glm4`,
`qwen2`, `qwen3`, [`qwen3_moe`](qwen3_moe.md), `qwen3_5_text`,
[`hrm_text`](recurrent_depth.md) or [`gemma3_text`](gemma3.md).
The Gemma 3 fixture stores at most 31 previous positions in its local layer.
Try `--lengths 30 31 32 33 64 65 --chunk-size 16` to cross both a retention
and a chunk boundary. For a synthetic stream, the
default lengths bracket a chunk boundary and extend to four chunks.
Use `--chunk-size 1` for token-by-token replay. The random models use a
257-entry vocabulary, two layers, SDPA and the specified seed. They use
CPU by default. Select a CUDA device with `--device cuda:0`.

For a local text checkpoint, save token IDs from its own tokenizer as one
tensor with `torch.save(ids, "ids.pt")`. Point `--checkpoint` at a local
directory accepted by CoAI's `AutoModelForCausalLM.from_pretrained`.
Use the extracted text tower for [Qwen3.5](hybrid_text.md).
The CLI reads the tensor on CPU with `weights_only=True`. Supplying
`--tokens` alone keeps the tiny random weights and requires IDs 0 through 256.

```sh
coai-bench long-context --checkpoint ./text-model --tokens ids.pt --lengths 127 128 129 1024 --chunk-size 128
```

## Use an existing model

```python
import json
import torch
from coai.models import AutoModelForCausalLM
from coai.harness import LongContextHarness

model = AutoModelForCausalLM.from_pretrained("./text-model", device="cpu")
ids = torch.load("ids.pt", map_location="cpu", weights_only=True)
harness = LongContextHarness(model, chunk_size=128, warmup=1, repeats=3)
report = harness.run(ids, lengths=(127, 128, 129, 1024))
print(json.dumps(report, allow_nan=False))
```

Pass unpadded `int32` or `int64` IDs shaped `[time]` or `[batch, time]`.
Every position is visible and scored according to the causal shift. A prefix
of length **L needs L + 1 IDs** within the model's position limit. The extra
ID is both the final prediction target and the input to a one-token append.
Use strictly increasing positive lengths. With supplied IDs and no lengths,
the harness uses the full width minus one. It runs in inference mode and
restores each module's previous training flag.

`benchmark_long_context(family="llama", tokens=ids, lengths=(63, 64, 65))`
builds a tiny model for a Python smoke test. `main(argv=None)` accepts the
same arguments as the `coai-bench long-context` command.

## Interpret a result

Each entry in `results` starts with an empty cache and the same input rows.

1. An uncached `encode` provides the reference. The output head projects
   one segment at a time to bound vocabulary workspace. The full hidden
   sequence and unchunked attention still need to fit on the device.
2. For each input interval `[start, end)`, cached `decode` must match every
   reference logit and every FP32 next-token negative log likelihood (NLL).
   The targets are `ids[:, start + 1:end + 1]`. The final logit predicts the
   next segment's first ID, including across an uneven tail. `boundary_error`
   is the maximum absolute logit difference at these edges. Each row's
   `mean_nll` averages all batch × L targets in nats.
3. One-shot and chunked `prefill` must match the reference at the last prompt
   position. The harness compares the complete final snapshots from segmented
   decoding and chunked prefill with one-shot prefill, including recurrent
   tensors. It then appends the held-out ID to the chunked cache and checks
   the resulting logits against the uncached final position.

The elementwise gate uses `abs(actual - reference) <= atol + rtol * abs(reference)`.
The defaults are `--atol 1e-5 --rtol 1e-4`. Choose tolerances appropriate for
the checkpoint precision. Nonfinite results fail the gate and affected
metrics become JSON `null`. A failed length retains diagnostics in `failures`
and skips timing. The CLI exits with status 1 for any failed length and 0
on success. Reports record weight and token sources without input IDs or paths.

### Logical cache growth

`kv_bytes` sums the grouped key and value tensors. `state_bytes` includes
other entries such as the convolution history and recurrent matrix.
`cache_bytes` sums all logical entries across the batch using each tensor's
element size and agrees with `DecoderCache.nbytes`. `bytes_by_name` shows the
breakdown. `kv_growth_bytes_per_token` divides the change from the previous
length by the added positions per row. Sliding windows can flatten this slope.

For the tiny FP32 models at batch size one, each full attention layer retains
2 × 2 KV heads × 8 elements × 4 bytes per position. Llama, Qwen3 and Qwen3 MoE have two
such layers, giving 256 bytes per position. The hybrid has one, giving 128
bytes per position plus 1,792 fixed bytes for its linear layer. Logical bytes
exclude allocator overhead, spare backing storage and temporary activations.

### Timing boundaries

`timings` separates uncached teacher forcing with tiled scoring, one-shot
prefill, chunked prefill and a single append to a prepared prefix. Each
segment also times `decode` with its prefix ready. Prefill projects only the
last prompt token. Segment decode projects every position. Each operation
reports raw milliseconds and their median after warmup. CUDA wall time
includes synchronization and reports the largest incremental allocation
above the resident baseline. CPU allocation peaks are `null`. Model loading,
data transfer and correctness checks run outside the timed calls.

## Four-decoder GPU check

The [raw measurements](benchmarks/long-context-3060.json) use FP32, a GeForce
RTX 3060 Laptop GPU, PyTorch 2.5.1, a batch of one and 128-token chunks.
Each family received the same synthetic IDs. Reproduce a row by changing
`--family` in the following command.

```sh
coai-bench long-context --device cuda --family qwen3_moe --lengths 127 128 129 1024 4096 --chunk-size 128 --warmup 1 --repeats 3
```

| Tiny decoder | KV at 4,096 | Fixed state | Maximum absolute logit error at 4,096 |
| --- | ---: | ---: | ---: |
| Llama | 1,048,576 B | 0 B | 1.19e-7 |
| Qwen3 | 1,048,576 B | 0 B | 1.19e-7 |
| Qwen3 MoE | 1,048,576 B | 0 B | 0 |
| Qwen3.5 text | 524,288 B | 1,792 B | 1.79e-7 |

Changing the feed-forward block from dense to routed kept KV growth unchanged
at this geometry. Replacing one of two attention layers with a recurrent
mixer halved the KV slope and added fixed-size state.
