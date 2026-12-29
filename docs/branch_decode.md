# Ragged decoding over one visual prompt

The [benchmark](../src/coai/harness/kv/branch_decode.py) compares
[shared branches](branches.md#continue-several-requests) with a replicated
batched cache. Both start from the same prepared prompt and consume the same
seeded text IDs, one per active request per step.

```sh
coai-bench branch-decode --family qwen3_vl --text-length 64 --requests 8 --steps 8 --tile-size 128 --warmup 1 --repeats 3 --device cpu --seed 142
```

For a prompt-length sweep, run the following in PowerShell. Each invocation
prints JSON and creates a new file. Existing files are protected.

```powershell
foreach ($length in 32, 256, 1024) {
    coai-bench branch-decode --family qwen3_vl --device cuda --text-length $length --requests 8 --steps 8 --tile-size 128 --warmup 2 --repeats 7 --seed 142 --output "decode-$length.json"
}
```

With `src` on `PYTHONPATH`, `python -m coai.harness.kv.branch_decode` accepts
the same arguments. Use `--help` for the families supported by the
[synthetic workload](../src/coai/harness/kv/branch_benchmark.py).
`--text-length` (also `--prompt-length`) counts question tokens.
`prompt_width` includes framing and media. The rotary cursor `next_position`
can differ from that width. Changing the question length can change the
random IDs drawn later, while each pair still receives identical inputs.

## What each trial runs

For eight requests and eight steps, `lengths` is `[8, 6, 4, 2, 8, 6, 4, 2]`.
Both paths process 40 tokens in batches of `[8, 8, 6, 6, 4, 4, 2, 2]`.
Each row consumes its last fixed token and leaves before the next step.
There is no sampling, EOS decision or decoding of padding.

- **Replicated** copies the prepared cache once per request with `select`
  inside each trial. It selects surviving slots only when the batch shrinks
  and calls `model.decode` once per step.
- **Shared** forks one group over the original prompt, then advances the
  surviving parents in the previous batch's order. `--tile-size` controls
  shared attention. The ordinary decoder uses its usual attention backend.

Before timing, a paired replay checks every active next-token logit, including
each row's last prediction. It materializes every branch at every step and
checks key masks, next positions and all layer keys and values against the
corresponding replicated row. Floating-point checks use `atol=2e-5` and
`rtol=3e-5`. A mismatch aborts before warmup.

`timings` records raw wall times and medians in milliseconds for a complete
decode, including row selection, token gathering, cache updates and output
projection. Prompt prefill, correctness checks and cache materialization are
outside timing. CUDA synchronizes at trial boundaries. Compare medians across
prompt lengths for a change in the faster path. Random small models measure
these two implementations, including scheduling and attention costs. They
cannot predict a serving crossover for trained checkpoints.

## Reading memory results

- `kv_bytes` measures logical keys and values after each step, before rows
  finishing that step leave. `shared` counts `prompt` once plus `private`.
  `replicated` counts the active batched cache. `peak_replicated_with_prompt`
  also counts the original prompt kept live for reuse. Peaks can occur at
  different steps. Masks, logits and temporary buffers are excluded.
- `timings.*.incremental_peak_bytes` is the largest PyTorch CUDA allocation
  increase over a trial's starting footprint across repeats. It includes
  additional retained state, overlapping cache copies and work buffers.
- `temporary_peak_bytes` uses a separate synchronized CUDA replay. For each
  step it subtracts the larger of live bytes just before and just after the
  step from the step's allocation peak, then reports the maximum difference.
  This measures excess above both boundaries. It includes overlapping
  snapshots and can miss transient allocations hidden by cache growth or
  release. It does not isolate attention workspace.

Both allocator metrics are `null` on CPU. They exclude allocator reserves
and memory outside PyTorch. Avoid other allocations on the measured device
in the same process. The three memory measures have different baselines and
cannot be added together.

## Single-token CUDA backend

`--device cuda` selects a device. Add `--decode-backend cuda` to run the
[split-KV operator](../src/coai/ops/cuda/shared_decode.cu) for the
shared path. The replicated path uses the model's ordinary attention.
The default shared backend remains `torch`. To use the accelerated path
from Python, choose it for the generation scope only.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Qwen2_5_VLProcessor
from coai.harness import MultimodalHarness
from coai.nn.attn.autoregressive import shared_decode_backend

device = "cuda" if torch.cuda.is_available() and not torch.version.hip else "cpu"
cfg = AutoConfig.for_model("qwen2_5_vl")
model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
prompt = Qwen2_5_VLProcessor(cfg)([[[1], torch.randn(3, 16, 24), [2]]], device=device)
harness = MultimodalHarness(model)
prefix = harness.prepare(prompt)
with shared_decode_backend("cuda" if device == "cuda" else "torch"):
    result = harness.generate_branches(prefix, [2, 4, 3], owners=[0, 0, 0], eos_token_id=[])
assert result.projected_tokens == 6
```

The [launcher](../src/coai/ops/attn/shared_decode.py) preserves independent
strides and storage offsets for the shared keys and values. The default
private path packs tokens separately without padding. With
[paged branches](branch_pages.md) it reads token-major storage through
a per-request page table. Each warp handles a partition of one
query head. The second kernel rescales local softmax statistics to a common
maximum before summing them. Empty partitions contribute zero mass. The
[attention decomposition](https://arxiv.org/abs/2402.05099) and
[partition merge](https://flashinfer.ai/2024/02/02/cascade-inference.html)
allow this implementation to avoid allocating a dense score matrix.

- The CUDA path requires NVIDIA hardware, NVRTC and inference mode or
  inputs with no gradient requirements. It accepts FP32, FP16 and BF16,
  including FP32 rotary Q/K with reduced precision V. Reduction uses FP32.
- Head widths range from 1 through 256. The channel stride of each
  nonempty prompt tensor must be one. Storage offsets use 32-bit indexing.
  The operator partitions automatically, independently of `--tile-size`.
- Longer query chunks continue through tiled PyTorch. Only shared attention
  calls in the selected context change. Raw prefill, SDPO and ordinary
  model decoding are unaffected.
- [Kernel tests](../tests/kernels/test_shared_decode.py) concatenate each
  row on CPU and use a dense FP64 softmax. They include irregular history
  lengths, strided storage, empty rows, window eviction, soft caps and
  a non-default CUDA stream.

## Paired runs for Qwen2.5-VL

These are FP32 random tiny models on an RTX 3060 Laptop GPU with PyTorch
2.5.1+cu121. Each row uses eight requests, eight decoding steps, 40
teacher-forced tokens, two warmups, five repeats and seed 142. The processor
adds 19 physical prompt slots to the question. The synthetic workload leaves
room for media positions when the question fills the default context.

```sh
coai-bench branch-decode --family qwen2_5_vl --device cuda --decode-backend torch --text-length 4096 --requests 8 --steps 8 --tile-size 256 --warmup 2 --repeats 5
coai-bench branch-decode --family qwen2_5_vl --device cuda --decode-backend cuda --text-length 4096 --requests 8 --steps 8 --tile-size 256 --warmup 2 --repeats 5
```

The linked files include raw samples. Each invocation measures its own
replicated control. The earlier 256 and 4,096 tiled reports predate the
`decode_backend` field. Times are medians in ms. Memory columns give peak
additional allocations over a prepared prompt in MiB.

| Question tokens | Shared backend | Shared ms | Replicated ms | Shared MiB | Replicated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | [Tiled](benchmarks/qwen2_5_vl-decode-256-3060.json) | 341.65 | 123.95 | 1.03 | 3.26 |
| 256 | [CUDA](benchmarks/qwen2_5_vl-cuda-decode-256-3060.json) | 198.50 | 136.61 | 1.03 | 3.26 |
| 4,096 | [Tiled](benchmarks/qwen2_5_vl-decode-4096-3060.json) | 1,036.73 | 144.13 | 1.03 | 48.32 |
| 4,096 | [CUDA](benchmarks/qwen2_5_vl-cuda-decode-4096-3060.json) | 221.14 | 140.74 | 1.03 | 48.32 |
| 16,384 | [Tiled](benchmarks/qwen2_5_vl-decode-16384-3060.json) | 685.09 | 123.37 | 1.03 | 192.51 |
| 16,384 | [CUDA](benchmarks/qwen2_5_vl-cuda-decode-16384-3060.json) | 181.47 | 180.15 | 1.03 | 192.51 |

Replication was faster at both shorter lengths. At 16,384 tokens the
two CUDA medians were within the observed run-to-run variation. At that
length, peak logical KV was 8,410,624 bytes for the shared path, including
the original prompt, and 67,194,880 bytes for the active replicated rows.
The allocator peaks above also include intermediate copies. These trials
exclude prompt prefill and compilation and cannot establish throughput
for a trained 7B checkpoint.

## Interleaved timing control

The two paired trials had different replicated medians, so the benchmark
also supports `--decode-backend compare`. It builds one model and one
prompt, checks both shared implementations against the same reference,
then rotates the order of all three paths. Six rounds give each path
two turns in each position. The file records each order and every duration.
Temporary memory is probed separately after timing.

```sh
coai-bench branch-decode --family qwen2_5_vl --device cuda --decode-backend compare --text-length 16384 --requests 8 --steps 8 --tile-size 256 --warmup 2 --repeats 6
```

| Question tokens | Replicated ms | Tiled ms | CUDA ms | Replicated MiB | Shared MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [256](benchmarks/qwen2_5_vl-interleaved-256-3060.json) | 77.55 | 213.11 | 128.29 | 3.26 | 1.03 |
| [4,096](benchmarks/qwen2_5_vl-interleaved-4096-3060.json) | 98.77 | 462.97 | 124.63 | 48.32 | 1.03 |
| [16,384](benchmarks/qwen2_5_vl-interleaved-16384-3060.json) | 138.35 | 956.50 | 100.62 | 192.51 | 1.03 |

At 16,384 tokens the interleaved trial favored shared CUDA. The separate
paired trial was nearly tied. Timing varied across runs, including the
replicated control. Neither protocol locates a stable crossover. Peak
allocations agreed across both protocols. The observed maximum absolute
logit and KV errors in the interleaved trials were below 1.8e-7.
