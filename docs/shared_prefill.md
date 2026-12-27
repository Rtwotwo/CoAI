# Batch new image prompts in a shared page pool

When several independent images arrive together, the model can encode them
in a single right-padded forward. A second reader of the same prompt borrows
its full pages. A related request with edited text retains prefix reuse.
The policy is opt-in and leaves saved checkpoints unchanged.

## Run locally

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llama4")).eval()
server = ContinuousBatcher(
    model, ContinuousLimits(4 << 20, max_active=3, max_prefill_tokens=512),
    decode_backend="paged", page_size=16,
    share_prefix_pages=True, batch_shared_prefill=True,
)
left = [torch.zeros(3, 16, 16), [44] * 24]
right = [torch.ones(3, 16, 16), [48] * 32]
for name, row in (("left", left), ("copy", left), ("right", right)):
    server.submit(name, row, namespace="session", max_new_tokens=4, stop_token_ids=())
first = server.step()
assert first[1].matched_tokens == first[0].prompt_tokens
stats = server.page_info()
assert stats.batched_rows == 2 and stats.full_hits == 1
assert server.last_step.prefill_tokens <= server.limits.max_prefill_tokens
while not server.idle:
    server.step()
assert server.info().active_kv_bytes == 0
```

The example uses random weights and processor-ready input. For real
outputs, load a supported local checkpoint with
`AutoModelForImageTextToText.from_pretrained(path)`, use its tokenizer
and preprocessing conventions, then select the backend before serving.
For native CUDA use `model.cuda().eval()` and `decode_backend="paged_cuda"`.
See [supported formats and runtime requirements](paged_continuous.md)
and [isolation and retirement](shared_pages.md). The engine owns one
stream and device and uses greedy decoding. Keep autocast disabled.

## When rows can share a forward

- Exact copies within a group depend on the first occurrence. They do
  not enter the model twice. Their writable final pages stay private.
- Admission first reserves each request's entire decode horizon. The
  planner only uses spare forward columns and work already saved by
  hits to cover padding. It checks the physical KV pool separately.
  The temporary model output, activations and media canvas require
  memory beyond the fixed pool.
- An existing page, a common initial page, different image tensor
  dtypes, or a missing pad ID for unequal lengths can split a group.
  Resolve the next row after the preceding pages have been published.
  This allows a newly encountered image to serve a later suffix.
- Llama 4 BF16 CUDA prefill retains the singleton path for numerical
  consistency. Set `batch_shared_prefill=False` for serial arithmetic
  on every model. The two paths can differ slightly in floating point.
- `page_info().cold_forwards` counts calls, including the multirow
  `cold_batches`. The number of cold requests evaluated is
  `cold_forwards - cold_batches + batched_rows`. The physical cost of
  a successful step includes `padding_columns` for that step. Take
  counter differences when measuring more than one step. Failed
  attempts can increase work counters.

## KV writes and error handling

The [planner](../src/coai/generation/shared_prefill.py) selects the last
visible hidden vector per row. It gathers rotary positions only at valid
native boundaries and uses the model's next coordinate at the prompt end.
The [arena](../src/coai/generation/shared_pages.py) reserves new page IDs
before writing. It schedules scatter on the owning stream before
publishing a branch to later readers on that stream. A synchronous failure releases the provisional
reservations. The caller must consume any committed decode events in
`AdmissionError.events` exactly once before retrying or cancelling.
A CUDA device fault requires handling at the worker level.

The [native kernel](../src/coai/kernels/cuda/paged_scatter.cu) scatters
all K/V planes in one launch. The [operator](../src/coai/kernels/paged_scatter.py)
validates destination uniqueness, visible lengths, storage bounds,
strides and input/output overlap. Use `coai.kernels.scatter_prompt_pages`
with `backend="torch"` for a standalone reference. Both paths preserve
skipped pages, padding and unused tails. Native scatter requires eager
CUDA execution. An indirect table of temporary input addresses cannot
safely be replayed in a CUDA graph.

## Reproduce the comparison

```console
python examples/shared_prefill.py
coai-bench shared-prefill --family llama4 --device cuda --lengths 256 384 512 --steps 5 --page-size 16 --repeats 5 --output prefill.json
```

The [raw measurements](benchmarks/shared-prefill-3060.json) compare two
shared engines on the same random FP32 model, same pool and identical
request order. Three different images and questions arrive with one
copy of the first prompt. Cancel the original after its first token,
then resubmit it while the duplicate remains live. Each run emits 25
tokens. Timing starts at submission and includes the replacement and
cancellation. The first-step clock stops after all initial requests
produce one token. Pool construction and one warm-up are excluded.

Each cell reports the physical input columns or the median time over
five alternating runs on an RTX 3060 Laptop GPU. The question lengths
exclude image expansion. Both engines use identical active KV capacity.

| Family | Serial columns | Batched columns | Serial first ms | Batched first ms | Serial total ms | Batched total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 1164 | 1548 | 118.99 | 66.38 | 205.40 | 150.18 |
| `internvl` | 1170 | 1554 | 96.48 | 45.99 | 159.25 | 120.67 |
| `llama4` | 1183 | 1557 | 185.81 | 68.03 | 358.77 | 253.10 |
| `llava` | 1200 | 1584 | 94.64 | 64.29 | 171.73 | 140.36 |
| `llava_next` | 1276 | 1644 | 127.73 | 81.09 | 209.07 | 158.87 |
| `ministral3_vl` | 1174 | 1554 | 131.93 | 75.64 | 222.41 | 174.99 |
| `mistral3` | 1174 | 1554 | 134.45 | 73.86 | 217.33 | 175.09 |
| `qwen2_5_vl` | 1170 | 1554 | 138.06 | 88.56 | 230.12 | 187.41 |
| `qwen3_vl` | 1170 | 1554 | 149.64 | 84.23 | 294.84 | 211.44 |
| `smolvlm` | 1164 | 1548 | 127.45 | 61.61 | 218.95 | 159.67 |

All greedy tokens matched. Maximum absolute log probability deviation
was below 4.8e-7. The median relative reduction across families was 44.0%
for the first step and 24.1% for the full trace. These measurements
cover the complete scheduling and copy policy. They do not isolate
the kernel or predict speedups on a trained large model. Highly skewed
lengths can increase padding and transient memory. Benchmark the actual
input distribution before enabling the option.

## Design references

- [Iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py)
  and [cache kernels](https://github.com/vllm-project/vllm/blob/v0.11.0/csrc/cache_kernels.cu)
