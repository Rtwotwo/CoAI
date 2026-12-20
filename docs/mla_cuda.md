# Native CUDA reads for multi-head latent attention

[🗜️ Cache layout](mla_cache.md) · [⚙️ CUDA kernels](../src/coai/kernels/cuda/mla.cu) · [🧩 PyTorch adapter](../src/coai/kernels/mla.py) · [🧪 Gradient tests](../tests/kernels/test_cuda_mla.py)

The native read computes the attention output without storing a separate
score or probability matrix for each head. It targets dense, unquantized
DeepSeek-V3 and Kimi K2 caches. It works on the same packed snapshots as the
PyTorch latent path. Model parameters and the default cache policy are unchanged.

## Run locally

Use an NVIDIA GPU, a CUDA build of PyTorch and [NVRTC](accelerated.md).
CoAI compiles the bundled sources on first use and launches them on the
current PyTorch stream. No pretrained weights are needed.

```sh
python -m pip install -e .
coai-bench mla --device cuda --include-cuda --length 2048 --suffix 8
python examples/mla_backward.py --device cuda
```

Set `mla_cache="latent_cuda"` in `DeepseekV3Config` or `KimiK2Config` to
choose native reads for cached calls. Uncached forwards still use the
configuration's ordinary attention backend. Use `inspect(..., use_cache=True)`
to differentiate through the prompt. The inference helpers disable autograd.
Choose `mla_cache="latent"` to use the portable PyTorch implementation.

The lower-level API accepts already absorbed queries. Supply a scale derived
from the original query width and any positional scaling. Here each query had
128 content coordinates and 64 rotary coordinates before absorption.

```python
import torch
from coai.kernels import cuda_mla_read

address = torch.randn(1, 8, 4, 576, device="cuda", requires_grad=True)
packed = torch.randn(1, 1, 2048, 576, device="cuda", requires_grad=True)
z = cuda_mla_read(address, packed, rank=512, scale=192 ** -0.5)
z.square().mean().backward()
assert z.shape == (1, 8, 4, 512)
```

## Reduction and gradients

For packed width **D** and latent rank **R**, the first R coordinates serve as
both content keys and values. The remaining coordinates serve only as keys.
One thread block normally processes a query and one history partition. Eight
warps maintain independent running maxima, sums and weighted latent vectors.
The block combines the partial sums after rescaling them to the same maximum.
When there are multiple partitions a second kernel merges their summaries.
An empty partition contributes zero, including when a whole row is masked.

The default partition count is the minimum of 16, the history length divided
by 1,024 rounded up and 192 divided by the number of query rows rounded up.
For the 576-wide, rank-512 geometry with at least 512 rows and a single
partition, four warps per block read adjacent rows independently. This
schedule permits cache reuse across queries and avoids a cross-warp merge.
The low-level `splits` argument accepts 1 to 32 nonempty partitions.

With N = batch × heads × query length, each extra reduction pass uses
`4 × N × splits × (R + 2)` bytes of temporary FP32 data when splits exceed
one. An inference call with a single partition writes directly to the output.
Autograd retains the input addresses and packed memory, any explicit mask,
and N records of R + 2 floats for the unrounded output, maximum and inverse
normalizer. No per-head attention map is retained.

For output gradient g, head output o, score probability p and token latent z,
the score derivative is `p × (g · z − g · o)`. The query kernel computes
`g · o` once per row. The memory kernel assigns each token to one warp and
sums over every sharing head and query. The latent receives both the scaled
score derivative and a direct `p × g` value contribution. Rotated coordinates
only receive the score derivative. Reconstructing probabilities trades
additional arithmetic for bounded state. Both reductions avoid global atomics.

## Single-layer cache append

The following observations used an RTX 3060 Laptop GPU with PyTorch 2.5.1
and CUDA 12.1. Each test appends to a resident prompt for one request using
random weights and full projection widths. Both columns use identical packed
prefixes. The comparison backend applies to the PyTorch read. The native
kernel is unchanged. Follow each link for all three candidates, including
the expanded K/V control, raw timings and numerical errors.

| Profile | Prefix + suffix | PyTorch → native working MiB | PyTorch → native median ms |
| --- | ---: | ---: | ---: |
| [DeepSeek-V3 FP32 eager](benchmarks/mla-cuda-v3-3060.json) | 4096 + 8 | 69.92 → 24.27 | 10.34 → 15.36 |
| [DeepSeek-V3 FP32 SDPA](benchmarks/mla-cuda-sdpa-3060.json) | 4096 + 8 | 45.85 → 24.27 | 16.44 → 15.08 |
| [Kimi K2 BF16 eager](benchmarks/mla-cuda-k2-3060.json) | 4096 + 8 | 29.83 → 10.38 | 4.25 → 9.39 |
| [DeepSeek-V3 FP32 eager](benchmarks/mla-cuda-single-3060.json) | 2048 + 1 | 13.36 → 10.13 | 5.33 → 7.59 |

The native path met both multi-token budgets. Eager latent reads were
faster for all three eager comparisons. Keep the portable path if it fits
and minimizes latency on your device. The CUDA profile is a memory option.

Working bytes include the original logical prefix and the measured peak
increase during append, including the replacement snapshot. Weights, inputs,
phase generation, initial cache setup and compilation are excluded. The
benchmark synchronizes the GPU and records wall time after four warmups.
A budget filters measured results after execution. See the
[measurement protocol](mla_cache.md#one-measured-append) for reference
tolerances. These figures describe one layer, with no feed-forward or
sampling cost.

```sh
coai-bench mla --family deepseek_v3 --length 4096 --suffix 8 --device cuda --warmup 4 --repeats 13 --include-cuda --budget-mib 32
coai-bench mla --family kimi_k2 --length 4096 --suffix 8 --device cuda --dtype bfloat16 --warmup 4 --repeats 13 --include-cuda --budget-mib 16
coai-bench mla --family deepseek_v3 --length 2048 --suffix 1 --device cuda --warmup 4 --repeats 13 --include-cuda
coai-bench mla --family deepseek_v3 --length 4096 --suffix 8 --device cuda --warmup 4 --repeats 13 --include-cuda --backend sdpa --budget-mib 32
```

## Forward and backward

The [gradient example](../examples/mla_backward.py) compares the complete
absorbed read including both projection contractions. It uses eight heads,
64 queries, 2,048 keys, rank 512, content and value width 128 and rotary
width 64. The [raw FP32 report](benchmarks/mla-cuda-vjp-3060.json) covers
three warmups and nine measurements of forward plus first derivatives.
Peak increases include the returned output and all three gradients. Input
buffers, the supplied cotangent, mask and CPU oracle are outside the interval.

| Backend | Extra peak MiB | Median ms | Largest relative L2 error among the three gradients |
| --- | ---: | ---: | ---: |
| Eager | 23.75 | 4.34 | 6.81e-7 |
| SDPA | 20.38 | 10.99 | 1.12e-6 |
| CUDA | 13.25 | 13.89 | 9.02e-7 |

The CPU FP64 oracle expands per-head keys and values. It checks the output
and derivatives with respect to the original query, packed memory and up
projection. Relative L2 errors must be at most 2e-5. The elementwise check uses
absolute tolerance 1e-5 and relative tolerance 1e-4. Add `--output run.json`
to either command to share a report with a fresh filename.

## Limits and references

- Query and memory must share FP32, FP16 or BF16 storage on one NVIDIA
  device. Inputs and scaled dot products must be finite in FP32. The
  maximum latent rank is 512 and the maximum packed width is 576.
- Without a mask the final query aligns with the final key. Explicit
  boolean visibility replaces causality at the operator boundary. The
  decoder combines padding and causal order before passing an explicit mask.
  Noncontiguous operands may require a copy.
- Native reads provide first derivatives and require zero attention dropout.
  Use eager for higher derivatives or inspecting attention maps. Dynamic
  appends still copy history, and attention work remains quadratic for a
  single full prefill. Performance on trained checkpoints and other GPUs
  remains unverified.
- The implementation uses the [Flash-Decoding reduction](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
  and [FlashAttention recomputation principle](https://arxiv.org/abs/2205.14135).
  The [DeepSeek-V3 implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)
  and the [V3-era FlashMLA interface](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/flash_mla/flash_mla_interface.py)
  document the latent geometry. The
  [newer upstream interface](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169)
  targets a different model generation. CoAI uses its own CUDA source and
  contiguous floating-point cache. It does not implement the external
  FlashMLA API, paged formats, V4.1 sparse attention or FP4/FP8 conversion.
