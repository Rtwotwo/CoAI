# Continuous batching for image-to-text generation

Use `ContinuousBatcher` when prompts arrive while other answers are still being
decoded. Each call to `step()` returns at most one text token per request. The
caller owns the event loop and routes tokens by ID. For an existing fixed
batch, see [variable-length prefill](prefill.md).

## Run it locally

This offline example uses a small randomly initialized Llama 4. For a trained
model, call `AutoModelForImageTextToText.from_pretrained(directory).eval()`
with a compatible local CoAI checkpoint. Supply pre-tokenized IDs and images
in the processor's input format.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llama4")).eval()
limits = ContinuousLimits(max_kv_bytes=4 << 20, max_active=2, resident_bytes=1 << 20)
engine = ContinuousBatcher(model, limits)
row = [torch.rand(3, 16, 32), [41, 42]]
engine.submit("photo", row, namespace="album", max_new_tokens=4, stop_token_ids=())
first, = engine.step()
assert first.index == 0
engine.submit("caption", row, namespace="album", max_new_tokens=2, stop_token_ids=())
while not engine.idle:
    for token in engine.step():
        print(token.request_id, token.index, token.token_id, token.finish_reason)
assert engine.info().completed == 2
engine.clear_namespace("album")
```

Run [the cancellation example](../examples/continuous.py) to interrupt an
answer and replay its image. Use distinct, server-assigned namespaces for
independent clients. A namespace partitions cached data. Authorization and
resource quotas remain the application's responsibility.

## Integration contract

- **Admission.** Unique live IDs, explicit nonempty namespaces and positive
  generation limits are required. Submission owns a copy of the processed
  CPU tensors. An impossible horizon or prompt fails immediately with
  `ValueError`. A full waiting queue raises `BufferError`. Apply backpressure
  before retrying. The processor can allocate temporary storage before
  queue admission, so also constrain raw inputs at ingress.
- **Order.** Each iteration decodes active rows, retires completions, then
  prefills one contiguous FIFO group in the oldest waiting namespace.
  A large request can delay smaller requests. The first event for a new
  request comes from prefill. All events become visible together, so a
  slow prefill can increase the gap between tokens for an active request.
- **Output.** Greedy log probabilities are computed in FP32 after excluding
  media IDs. Indices start at zero. An EOS token is returned once with
  `finish_reason="eos"`. Omit stop IDs to use configured EOS, or pass
  `stop_token_ids=()` for a fixed horizon. The final length-limited
  event has `finish_reason="length"`.
- **Cancellation.** `cancel(id)` retires queued or active work between
  iterations. It returns false for missing IDs. Reusable prompt KV may
  remain resident. `clear_namespace(name)` evicts those entries and cancels
  outstanding work in that namespace. Avoid reusing IDs until downstream
  consumers have drained all previously returned events.
- **Recovery.** A failed decode leaves every logical cursor unchanged.
  A subsequent prefill failure raises `coai.inference.AdmissionError`.
  Deliver `exc.events` exactly once before retrying. The IDs in
  `exc.request_ids` remain queued. Inspect `exc.__cause__` and cancel bad
  inputs. These guarantees concern recoverable in-process exceptions.
  A dead process or a failed CUDA context requires external recovery.
- **Ownership.** Use one synchronous owner, one device and the original
  CUDA stream. Recursive or overlapping engine calls fail. Keep the model
  in eval mode, with autocast disabled. Drain requests before changing
  weights or compute policy, then call `reset()`. Reset drops all work,
  cache entries and counters. No networking, sampling or tokenizer is
  provided by this scheduler.

## Memory and execution

This section describes the default packed backend. For direct CUDA
reads and page-rounded admission, see [paged decoding](paged_continuous.md).

The ten full-history decoders below use a common processor and cache
contract. Each active request reserves one private slab of shape
`[P + T - 1, 2 * layers, kv_heads, head_dim]`. P counts expanded prompt
positions, T is the generation limit. The final token needs no KV.
The scheduler copies only the new KV column back into the slab. A
singleton reads the existing history directly. A multi-row call builds
a temporary left-padded cache, respecting each row's rotary cursor and
attention mask. Llama 4 temperature boundaries can split decode groups.
CUDA BF16 Llama 4 uses row-wise calls for numerical consistency.

`max_kv_bytes` reserves the entire `resident_bytes` allowance plus active
slabs. Size the deployment separately for weights, masks, vision tensors,
prompt caches, temporary dense history, model outputs and allocator
headroom. `max_prefill_tokens` limits one padded prompt rectangle.
`max_decode_tokens` limits each decode rectangle including the next
column. Multiple groups may run per step. `info()` separates used columns,
reserved slots, resident tensors and waiting bytes. `last_step` exposes
the latest group membership without retaining prior requests.

For variable-resolution images, estimate P from the actual processor output.
Use the same prompt format as `submit` and count expanded image positions.
For example, a generation limit of four needs three additional columns.

```python
from coai.harness.kv.prefill_inputs import encode_prompts

prompt, = encode_prompts(model.config, [row])
positions = prompt["input_ids"].size(1)
assert positions <= limits.max_prefill_tokens
assert positions + 3 <= limits.max_decode_tokens
```

## Reproduce the trace

```sh
coai-bench continuous --family llama4 --repeats 1
coai-bench continuous --family llama4 --device cuda --repeats 3 --output trace.json
```

Use a fresh output path and a dedicated process for CUDA peak counters.
[Raw GPU traces](benchmarks/continuous-3060.json) include all measured
requests and the scheduling decisions for one untimed validation run per
policy. All runs use seed 314, tiny random FP32 models, PyTorch 2.5.1+cu121
and one RTX 3060 Laptop GPU. These measurements describe local scheduling
costs at this shape. Measure trained models on deployment hardware before
setting latency targets.

Seven arrivals are tied to iterations. At step two the scheduler cancels
one live request and one queued request. A repeat of the cancelled image
can reuse the prompt. An identical prompt in a second namespace must miss.
The isolated baseline serves only the six requests that returned tokens,
serially, with no queue delay. Every policy emits 25 tokens. Each answer
is checked against a full causal forward including its image and emitted
history. The maximum absolute log probability difference was below 5e-7.

Each cell reports **elapsed / first token / inter-token gap** in ms.
Elapsed is the median of three complete traces with rotating policy order.
First token is the median across all 18 served requests, measured from
submission including processing and waiting. Gap is the median across
all 57 adjacent token pairs within individual requests. The continuous
policies allow three active rows. The resident variant reserves 1 MiB
for prompt reuse within the same 4 MiB logical KV limit.

| Family | Isolated | Continuous | Continuous with residency |
| --- | ---: | ---: | ---: |
| `idefics3` | 883.74 / 52.57 / 29.46 | 589.38 / 108.92 / 66.21 | 672.01 / 149.56 / 54.38 |
| `internvl` | 797.09 / 41.20 / 26.49 | 465.50 / 105.55 / 59.14 | 467.37 / 114.90 / 43.39 |
| `llama4` | 2003.74 / 101.69 / 68.20 | 1369.72 / 289.85 / 159.52 | 1236.06 / 307.90 / 131.80 |
| `llava` | 960.96 / 42.65 / 32.44 | 525.62 / 103.05 / 61.60 | 570.46 / 156.08 / 47.69 |
| `llava_next` | 887.99 / 51.55 / 32.08 | 496.05 / 118.34 / 61.92 | 474.07 / 118.06 / 50.76 |
| `ministral3_vl` | 920.35 / 60.95 / 32.40 | 570.34 / 121.27 / 61.09 | 544.99 / 139.68 / 48.96 |
| `mistral3` | 1040.25 / 64.17 / 33.55 | 665.87 / 137.11 / 68.04 | 640.64 / 177.62 / 57.12 |
| `qwen2_5_vl` | 662.39 / 44.34 / 19.36 | 450.39 / 101.63 / 53.03 | 516.27 / 117.33 / 43.21 |
| `qwen3_vl` | 920.45 / 51.96 / 32.14 | 606.81 / 114.09 / 67.28 | 592.74 / 152.04 / 57.14 |
| `smolvlm` | 704.56 / 44.09 / 22.35 | 494.22 / 108.22 / 62.24 | 592.79 / 117.42 / 53.46 |

Grouping reduced decode calls from 19 to 10. In this trace total time
decreased in all ten families, while both first-token latency and the
median gap increased. Caching improved elapsed time in some families
and added overhead in others. Benchmark the expected hit rate and arrival
pattern before reserving prompt memory.

## Implementation references

- [Orca iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)
- [vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py)
- [Transformers Llama 4 attention](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py)
- [CoAI scheduler](../src/coai/inference/continuous.py), [KV slots](../src/coai/generation/decode_slots.py)
  and [trace harness](../src/coai/harness/kv/continuous.py)
