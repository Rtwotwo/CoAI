# Attention Lab

[🏠 CoAI](../README.md) · [🔭 Attention catalog](../src/coai/nn/attention/README.md) · [🧪 Harness source](../src/coai/harness/attention_benchmark.py) · [📏 Raw GPU measurements](benchmarks/attention-3060.json)

## Run a local comparison

Start with synthetic inputs. All weights are random and all computations are local.
The installed CLI runs the same code as the Python API.

```sh
python -m pip install -e .
coai-bench attention --lengths 32 128 --repeats 3
```

Use this command to reproduce the GPU workload on your device. Choose a new
output filename on every run to preserve earlier measurements.

```sh
coai-bench attention --device cuda --lengths 128 512 2048 --repeats 7 --warmup 2 --output attention.json
```

Select specific operators with `--operators gqa gqa_masked`, adjust recurrent
chunk lengths with `--chunk-size 16`, or request `--dtype bfloat16` on supported
hardware. For each workload the harness checks a full prefill, one cached token,
a second continuation from the same prompt and the original cache contents.
A numerical mismatch or failed CUDA trial makes the CLI exit nonzero.
Successful cases remain in the JSON alongside failed ones.

```python
from coai.harness import AttentionBenchmarkConfig, AttentionHarness

settings = AttentionBenchmarkConfig(lengths=(16, 33), width=64, heads=4, kv_heads=2)
report = AttentionHarness(settings).run(["gqa", "gdn", "kda"])
for row in report["results"]:
    if row["status"] == "ok":
        print(row["operator"], row["length"], row["cache_bytes"], row["decode"]["median_ms"])
    else:
        print(row["operator"], row["status"], row.get("reason"))
```

## Scope

The input shape is `[batch, time, width]`. Each case measures a single attention
module including projections and cache construction. The timed region excludes
input generation, verification, residual connections, the MLP and vocabulary
projection. A decode timing appends a single new token to the same initial
snapshot on each repeat. It includes the cost of creating a branchable snapshot.
Hardware, software version, shape, dtype, seed, check errors and individual
timings are recorded. Different operators can have different parameter counts.

| Operator | Time mixer | Correctness reference |
| --- | --- | --- |
| `gqa` | Qwen3.5 gated grouped-query attention with partial RoPE | Eager attention with explicit causal visibility |
| `gqa_masked` | The same weights with an all-visible key mask forcing explicit SDPA visibility | Eager attention with the same key mask |
| `gdn` | Qwen Gated DeltaNet with grouped keys and a depthwise QKV filter | Serial scalar-decay delta recurrence |
| `kda` | Kimi Delta Attention with channel-wise decay and three causal filters | Serial channel-decay delta recurrence |

The harness checks the first 33 positions or fewer against the matching
reference. This bounds the eager reference's quadratic score allocation.
At every requested length it also compares the complete prompt and both
branches with uncached full passes. A divergence identifies the phase and,
when possible, the first zero-based token and batch row or the affected cache
key. A separate [gradient test](../tests/harness/test_attention_benchmark.py)
checks the implicit mask, one-token continuation and multi-token suffix against
a full eager pass, including gradient flow through the cached prefix.

## Why the mask changes

PyTorch SDPA's implicit causal bias starts at the top left of the score matrix.
For a square unpadded prefill this matches causal decoding. An appended token
sits in the last row of the full sequence and may read every retained key.
The [shared rotary decoder](../src/coai/nn/rotary_decoder.py) therefore enables
implicit causal SDPA on square prompts and unrestricted SDPA for single-token
appends when all keys are visible. A multi-token cached suffix retains an explicit
right-aligned mask. Padding and active sliding windows keep their restrictions.

For a two-token suffix after three cached positions the visible keys are

```text
            key 0  1  2  3  4
query 3         1  1  1  1  0
query 4         1  1  1  1  1
```

See [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
and [Transformers dispatch](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/integrations/sdpa_attention.py).
The measured mixers follow the [Qwen3.5 text configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json),
[Gated Delta Networks](https://arxiv.org/abs/2412.06464) and
[Kimi Linear](https://arxiv.org/abs/2510.26692). The recurrent cases exercise
individual mixers, each with its own reference and parameterization.

## One measured GPU workload

The [recorded sweep](benchmarks/attention-3060.json) used PyTorch 2.5.1+cu121
on an RTX 3060 Laptop GPU, FP32, batch one, width 64, four value heads, two
grouped key heads for the Qwen mixers and chunk length 32. Each median uses
seven samples after two warmups. The following rows show 2,048 prompt tokens.

| Mixer | Prefill ms | Extra prefill peak MiB | Decode ms | Logical cache KiB | Bytes per append |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA, implicit | 2.43 | 4.08 | 1.69 | 512 | 256 |
| GQA, explicit all-valid keys | 4.52 | 42.60 | 2.02 | 512 | 256 |
| Gated DeltaNet | 72.33 | 4.27 | 1.42 | 5.50 | 0 |
| Kimi Delta Attention | 74.90 | 5.49 | 1.65 | 6.25 | 0 |

The explicit control includes creation of the all-valid key mask. This compares
two supported call patterns on identical weights. GQA had the lowest prefill
latency here. The two chunked PyTorch recurrences used constant cache space
over the measured lengths and took longer to prefill. A hybrid stack with
any full-attention layers still has a growing KV cache.

CUDA timings use stream events. The peak uses a separate warmed call and
counts additional PyTorch-allocated bytes above the inputs and resident
parameters. Decode starts with the prefix already live. CPU runs use wall
time and report null peaks. Logical cache bytes sum tensor sizes, excluding
allocator reservations, Python objects and other live buffers. A speedup in
this benchmark does not establish end-to-end serving throughput or model quality.

For another device, include the raw JSON, exact command, source revision and
any precision or backend overrides. Compare ratios only when shapes and
precision match. Keep mismatch diagnostics and slower trials in the record.
