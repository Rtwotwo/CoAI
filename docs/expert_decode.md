# Llama 4 top-1 expert decoding

[MoE forward](../src/coai/models/language/llama4/modeling_llama4.py) · [CUDA operator](../src/coai/kernels/routed_swiglu.py) · [Benchmark](../src/coai/harness/expert_decode.py) · [Tests](../tests/harness/test_expert_decode.py)

When does requesting CUDA reduce the wall time of one `Llama4TextMoe`
forward? Both paths run the router, top-1 selection, input-weighted
SwiGLU, the dense shared expert and the final sum. The benchmark excludes
attention, other decoder layers, KV storage, token selection and serving.
It measures neither isolated kernel latency nor full-model generation.

## Run from an installed wheel

Start with the single-stream CPU oracle. It requires FP32 and runs a
separate per-token calculation of the routed contribution and shared
projection. Both backend requests exercise eager dispatch on CPU.

```sh
coai-bench expert-decode --device cpu --tokens 1 8 9 --dim 32 --intermediate-size 48 --experts 4 --warmup 0 --repeats 1
```

For an RTX 3060 Laptop GPU with 6 GB, use a CUDA build of PyTorch and
NVRTC. Run each command in a fresh process on an idle device. The two
runs use the same matrix sizes and seed. The second submits twice as
many one-token sessions at each point.

```sh
coai-bench expert-decode --device cuda --dtype float16 --dim 2048 --intermediate-size 4096 --experts 16 --tokens 1 2 3 4 5 6 7 8 9 16 --streams 1 --seed 203 --max-mib 1024 --warmup 5 --repeats 20 --output expert-3060-1stream.json
coai-bench expert-decode --device cuda --dtype float16 --dim 2048 --intermediate-size 4096 --experts 16 --tokens 1 2 3 4 5 6 7 8 9 16 --streams 2 --seed 203 --max-mib 1024 --warmup 5 --repeats 20 --output expert-3060-2streams.json
```

From a checkout with `src` on `PYTHONPATH`, replace
`coai-bench expert-decode` with `python -m coai.harness.bench expert-decode`.
The command prints strict JSON and can create a new `--output` file.
Choose a fresh name on each run. Keep the exact command and source
revision alongside each report.

```python
from coai.harness.expert_decode import benchmark_expert_decode

report = benchmark_expert_decode(tokens=(1, 8, 9), dim=32, intermediate_size=48,
                                 experts=4, warmup=0, repeats=1)
for row in report["measurements"]:
    print(row["tokens"], row["timings"]["cuda"]["effective_backend"], row["speedup"])
```

## Interpret a report

Each `coai.expert_decode.v1` measurement uses `[tokens, 1, dim]` per
stream. The same layer and inputs serve both requests and all repeats.
A local seeded generator fills one set of random normal weights with
standard deviation `1 / sqrt(fan_in)` and draws standard normal inputs.
Each stream gets its own input and smaller batches reuse its leading
rows. `expert_counts` gives the top-1 histogram for each stream.

An untimed probe observes calls to the eager expert module. The native
path reads its packed weights directly. The probe is removed before
timing. Read `timings.cuda.effective_backend` to distinguish these cases.

| Device | Rows per stream | Effective CUDA request | `fallback_reason` |
| --- | ---: | --- | --- |
| CPU | Any | eager | `cpu` |
| NVIDIA CUDA | 1–8 | cuda | `null` |
| NVIDIA CUDA | 9 or more | eager | `tokens_gt_8` |

For example, two streams at eight rows each can both use the native
operator. One stream at 16 rows falls back. On native rows, `speedup`
is the eager median divided by the CUDA median. Values above one favor
CUDA. Look for adjacent native rows on opposite sides of 1.0 and
check the raw samples for noise. Fallbacks have a null ratio. The default eight-row
dispatch limit alone gives no evidence of a performance crossover.

## Tune the native dispatch limit

Set `expert_max_rows` on `Llama4TextConfig` or pass
`--expert-max-rows` to the benchmark. It applies per forward to the
product of batch and time. Old configs keep eight. The threshold only
affects the optional CUDA backend. Training, autocast and CPU retain
eager execution. CoAI omits this runtime control from Transformers exports.

The [single-stream](benchmarks/expert-3060-1stream.json) and
[two-stream](benchmarks/expert-3060-2streams.json) records use the
eight-row default. At eight rows per stream the complete MoE forward
took 9.77 versus 2.51 ms with one stream, and 26.35 versus 5.45 ms with
two. Each comparison uses equal work within the pair.

For the [wider sweep](benchmarks/expert-3060-sweep.json) we raised the
limit to 256 for measurement only. Reproduce it with the following command.

```sh
coai-bench expert-decode --device cuda --dtype float16 --dim 2048 --intermediate-size 4096 --experts 16 --tokens 8 9 16 24 32 48 64 96 128 192 256 257 --expert-max-rows 256 --streams 1 --seed 203 --max-mib 1024 --warmup 5 --repeats 20 --output expert-3060-sweep.json
```

| Rows | Eager median ms | Requested CUDA median ms | Effective path | Speed ratio |
| ---: | ---: | ---: | --- | ---: |
| 8 | 10.45 | 2.95 | cuda | 3.54× |
| 9 | 10.70 | 2.79 | cuda | 3.83× |
| 16 | 12.37 | 3.97 | cuda | 3.12× |
| 24 | 14.00 | 5.47 | cuda | 2.56× |
| 32 | 15.39 | 7.03 | cuda | 2.19× |
| 48 | 14.06 | 9.84 | cuda | 1.43× |
| 64 | 14.55 | 12.69 | cuda | 1.15× |
| 96 | 17.68 | 19.72 | cuda | 0.90× |
| 128 | 15.56 | 25.25 | cuda | 0.62× |
| 192 | 18.39 | 39.60 | cuda | 0.46× |
| 256 | 21.25 | 52.78 | cuda | 0.40× |
| 257 | 17.91 | 18.45 | eager | n/a |

The median winner changed between 64 and 96 rows on this synthetic
workload. At 257 both requests used eager execution. Keep the original
limit until you have measured your routing distribution, device and
precision. A [visual scoring replay](prefix_streams.md) also measures
the effect of the threshold outside the isolated layer.

## Correctness and timing

* Evaluation uses inference mode with autocast disabled. Router logits
  must match exactly. Output comparisons run in FP32 with elementwise
  `atol + rtol * abs(eager)`. Both tolerances default to `3e-5` for FP32,
  `0.003` for FP16 and `0.022` for BF16. Override them with `--atol` and
  `--rtol`. Nonfinite values or failed checks abort before timing that
  shape and prevent publication of a partial report.
* Each shape starts with the audit, including any first-use compilation,
  followed by the requested warmup pairs. Recorded rounds alternate
  eager first, CUDA first. `milliseconds` lists samples in round order
  for each request. `median_ms` summarizes the synchronized wall time.
* CUDA synchronizes the device before starting the clock and again before
  stopping it. A multi-stream sample includes Python submission on one
  host thread and completion of all streams. Eager dispatch can block
  that thread. Separate streams allow overlap without guaranteeing it.
  Compare equal `total_tokens` when studying how the work is divided.

## Memory and scope

Before constructing the module or inputs, the benchmark checks
`--max-mib` (default 1,024 MiB) against the largest requested batch.
For model width D, intermediate width H, expert count E, streams S and
maximum tokens N, the estimate includes both terms below.

* `weight_bytes = element_size * D * (3 * H * (E + 1) + E)` covers one
  packed bank, the shared expert and the router in the target dtype.
* `workspace_budget_bytes = 64 * S * N * (D + H + E + 4)` reserves room
  for inputs, forward temporaries, indices, both outputs and FP32 checks.

On CUDA the available budget also leaves the larger of 20% of free
memory and 32 MiB per stream unused. This estimate cannot guarantee
space against fragmentation, library allocations or other processes.
The benchmark resets device peak counters per timed CUDA sample.
`incremental_peak_bytes` is the largest increase in PyTorch allocated
bytes over the pre-call baseline, excluding resident weights and inputs.
CPU reports `null` for this measurement.

The laptop commands use about 816 MiB of synthetic FP16 weights.
Report results only for the tested shapes and hardware. Repeat the
measurement at the intended matrix sizes and routing distribution
before drawing conclusions about [Scout or Maverick](llama4_text.md).
Check [end-to-end replay](image_edits.md) before changing any default.
