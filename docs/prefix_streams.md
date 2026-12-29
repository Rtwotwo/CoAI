# Sharing image prefixes across CUDA streams

[Example](../examples/prefix_streams.py) · [Prefix store](../src/coai/generation/prefix/store.py) · [Candidate scoring](../src/coai/harness/vlm/multimodal.py) · [GPU traces](benchmarks/prefix-streams-3060.json)

Use one store per evaluation model. Each namespace identifies an authorized
group of requests. An exact hit issues a private snapshot usable even after
the store evicts its copy. Pass a handoff to a trusted consumer when the
same issued prefix should supply several read-only continuations.

## Hand one issued snapshot to another stream

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = AutoConfig.for_model("llama4")
model = AutoModelForImageTextToText.from_config(config).to(device).eval()
processor = Llama4Processor(config)
prompt = processor([[[1, 2], torch.rand(3, 16, 32), [10, 11]]], device=device)
store = MultimodalPrefixCache(model, block_size=4, coalesce_kv=True,
                              max_bytes=1 << 20, max_feature_bytes=1 << 18)
issued = store.prefill(prompt, namespace="owner-a")
ticket = issued.handoff()
store.clear(namespace="owner-a")

def extend():
    snapshot = ticket.acquire()
    logits, cache = model.decode(torch.tensor([[12, 13]], device=device), snapshot.cache)
    return logits.cpu(), cache.length

if device.type == "cuda":
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        logits, width = extend()
else:
    logits, width = extend()
assert width == issued.cache.length + 2
```

Call `handoff()` on the producer after its final write. Call `acquire()`
on **each** consuming stream before reading or dispatching work. On CPU
the same handle returns the original result. A handoff is process-local
and shares the same tensors. Do not mutate them, distribute a handle to
an unrelated user, or change model weights during inference. If the next
stage consumes a new decoder result on a different stream, order that
transfer separately. The example moves the small output to CPU before
leaving the worker stream.

## Keep worker memory bounded

For a long-running process, create streams at startup and keep the same
thread assigned to each stream. PyTorch can retain a [cuBLAS workspace](https://docs.pytorch.org/docs/2.12/notes/cuda.html#cublas-workspaces)
for each handle and stream combination. On the tested RTX 3060 Laptop
GPU with PyTorch 2.5.1+cu121, even an independent matrix multiplication
on a fresh stream added 8,519,680 bytes of live allocations. Clearing a
prefix namespace only drops its resident entries. Budget separately for
issued snapshots, model weights, workspaces and temporary tensors.

The [bounded worker example](../examples/prefix_workers.py) uses two
single-thread executors, two fixed consumer streams and one image at a
time. Each request evicts the cached prompt before decoding. Both answers
must match fresh forwards. Run the CUDA check in a dedicated process.

```sh
python examples/prefix_workers.py --device cpu
python examples/prefix_workers.py --device cuda --rounds 40 --max-growth-bytes 0
```

The optional threshold checks the largest increase in live PyTorch
allocations after a completed request relative to two warmup requests.
It excludes allocator reserves and transient peaks during decoding.
Synchronization after each request makes this a lifetime check. Use the
separate timing command below for latency measurements. When staging
variable shapes or other workloads, choose a budget for the target device.

## Score several answers without repeating the prompt

```python
from coai.harness import MultimodalHarness

harness = MultimodalHarness(model)
prefix = harness.prepare(prompt, prefix_cache=store, namespace="owner-a")
answers = torch.tensor([[[16, 17, 18], [23, 24, -100], [8, -100, -100]]], device=device)
lengths = torch.tensor([[3, 2, 1]], device=device)
workers = tuple(torch.cuda.Stream(device=device) for _ in range(2)) if device.type == "cuda" else ()
scores = harness.score_borrowed(prefix, answers, lengths, streams=workers)
reference = harness.teacher_force(prompt, answers, lengths)
torch.testing.assert_close(scores.log_probs, reference.log_probs, rtol=3e-5, atol=2e-5)
print(scores.sums, scores.best(length_normalize=True))
```

Make the model, prepared prefix and candidate tensors ready on the calling
stream. Passing no workers keeps scoring on that stream. Otherwise supply
distinct side streams on the same GPU. Each candidate column reads the
original batch in row order. Its first token uses the existing vocabulary
scores. The decoder receives only the required text suffix, and a one-token
answer skips it entirely. Workers own distinct output columns, then the
caller waits for the workers it started, even if decoding raised an error.
A decoder can still allocate KV when it appends text.

Choose `score()` to bound the number of selected rows per forward.
`score_borrowed()` requires enough memory for the full batch per active
stream. For models with dedicated shared attention, `score(shared=True)`
is a third option. The [paged branch API](branches.md) keeps its original
single-thread, single-stream ownership rules.

## What the cache protects

A host lock serializes mutation of the cache index. A CUDA event records
completion of a group of newly copied KV blocks, projected features or a
packed span. Cross-stream readers wait only on the groups they use and
register each allocation with the caching allocator. A span shortened by
an eviction publishes a fresh event. No event is created on CPU. Ordinary
cache reads do not introduce a device-wide synchronization. Planning can
still involve host transfers, and profiling can explicitly synchronize.

The [PyTorch stream guide](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams)
explains ordering. [Tensor.record_stream](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html)
covers storage lifetime after eviction. The application remains responsible
for placing inputs and parameters on the right device, making them ready
for the initial call and keeping the model alive until work completes.
The global and per-namespace limits charge resident payloads. Issued KV,
stream workspaces and allocations awaiting reuse are outside those limits.

## Measure a local installation

```sh
coai-bench prefix-streams --family llama4 --repeats 1
coai-bench prefix-streams --family mllama --device cuda --streams 2 --repeats 5
coai-bench prefix-streams --family llama4 --device cuda --streams 2 --expert-backend cuda --repeats 5
```

The [recorded measurements](benchmarks/prefix-streams-3060.json) used one
RTX 3060 Laptop GPU and PyTorch 2.5.1+cu121. Each family used tiny random
FP32 weights, two prompts, four right-padded alternatives per prompt and a
maximum answer length of four. Eleven families restored a complete cached
prompt. Mllama prepared its own cross-attention memory. The final line
repeats Llama 4 with native expert decoding enabled.

Each path warms once, then runs five timed rounds in rotating order. The
table reports median wall milliseconds and the highest incremental PyTorch
allocation in bytes. Preprocessing, prefill, validation and initial kernel
compilation are outside the timing. Every timed result is checked against
full teacher forcing, including the winning candidate. The fork baseline
groups flattened rows in pairs. Borrowed scoring groups by candidate, so
the amount of padding processed in a forward can differ.

| Family | Fork ms | Borrow ms | Two streams ms | Fork bytes | Borrow bytes | Two streams bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `smolvlm` | 57.86 | 59.45 | 64.47 | 100864 | 58368 | 58368 |
| `internvl` | 65.86 | 55.78 | 69.50 | 1169920 | 1085440 | 1085440 |
| `mistral3` | 74.48 | 83.06 | 61.55 | 107520 | 61952 | 61952 |
| `ministral3_vl` | 119.78 | 120.85 | 104.35 | 108032 | 62464 | 62464 |
| `llama4` | 308.86 | 300.88 | 316.88 | 139776 | 69632 | 69632 |
| `llava` | 106.14 | 110.54 | 107.38 | 90112 | 54784 | 54784 |
| `llava_next` | 104.14 | 109.77 | 106.42 | 137216 | 81408 | 81408 |
| `idefics3` | 100.85 | 85.43 | 89.40 | 139776 | 62464 | 62464 |
| `gemma3` | 153.36 | 192.85 | 189.10 | 134144 | 76288 | 76288 |
| `paligemma` | 117.57 | 116.39 | 118.86 | 199168 | 98304 | 98304 |
| `mllama` | 168.22 | 159.69 | 155.87 | 150016 | 59392 | 59392 |
| `loopvl` | 260.68 | 321.59 | 316.85 | 1507328 | 536064 | 536064 |
| `llama4_cuda` | 130.35 | 124.66 | 128.96 | 139776 | 69632 | 69632 |

The borrowed paths used less incremental memory on these workloads.
Latency improved for some families and increased for others. Separate
streams do not guarantee overlapping execution. The timed driver submits
work from a single host thread. [Threaded handoff tests](../tests/generation/test_threaded_prefix_handoff.py)
exercise independent consumers and concurrent clearing separately.
These measurements cannot establish production service throughput.

## Exercise the expert threshold in the decoder

```sh
coai-bench prefix-streams --device cuda --family llama4 --text-tokens 128 --width 12 --expert-backend cuda --expert-max-rows 64 --repeats 5
```

The [three runs](benchmarks/llama4-prefix-limits-3060.json) used the
same inputs and seed, four alternatives and two prompts with 128 and
127 question tokens. We compared the eager model with CUDA requested
at limits of 8 and 64 rows. A full-width answer column decodes 22
flattened token rows. The winners were identical on every path.

| Expert setting | Fork ms | Borrow ms | Two streams ms |
| --- | ---: | ---: | ---: |
| Eager | 295.13 | 369.14 | 366.68 |
| CUDA, limit 8 | 300.30 | 394.58 | 439.70 |
| CUDA, limit 64 | 162.52 | 174.66 | 198.98 |

These are medians of five local scoring rounds with tiny four-expert
weights. The [separate MoE benchmark](expert_decode.md) uses larger
matrices with 16 experts. Recheck both latency and memory with your
own prompts before changing the eight-row default.
