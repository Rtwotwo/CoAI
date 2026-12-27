# Split-KV decoding

[Kernel](../src/coai/kernels/cuda/attention.cu) · [Python API](../src/coai/kernels/attention.py) · [Benchmark](../src/coai/harness/split_decode.py) · [RTX 3060 Laptop measurements](benchmarks/split-decode-3060.json)

## Run from an installed wheel

```sh
coai-bench split-decode --device cpu --lengths 128 512
coai-bench split-decode --device cuda --dtype float16 --lengths 128 512 2048 8192 16384 --warmup 7 --repeats 21 --output decode.json
```

CPU validates both logical layouts against PyTorch SDPA. The CUDA command
times the single-pass and selected kernels on the same inputs after checking
both against FP32 SDPA. The optional `--splits` override accepts 1 to 128
on CUDA. One forces the single-pass implementation. The default selector
uses logical key length, query parallelism, head width and the sliding
window to cap extra workspace at 1 MiB. An explicit request exceeding
64 MiB of partial results fails before allocating the workspace.

The package ships CUDA sources. Native inference needs NVIDIA hardware, a
CUDA build of PyTorch and an available NVRTC compiler. First use compiles
the kernels on the active device. Run a warmup for each device and dtype
before serving traffic. Supported dtypes are FP32, FP16 and BF16. Use the
ordinary PyTorch backend on CPU and for gradient-based attention.

```python
import torch
from coai.kernels import grouped_causal_attention

device = "cuda" if torch.cuda.is_available() else "cpu"
q = torch.randn(1, 8, 1, 64, device=device)
k = torch.randn(1, 2, 2048, 64, device=device)
v = torch.randn_like(k)
with torch.inference_mode():
    out = grouped_causal_attention(q, k, v, backend="cuda" if q.is_cuda else "torch")
assert out.shape == q.shape and torch.isfinite(out).all()
```

## Storage and visibility

The operator uses lower-right causal alignment for appended queries.
`key_starts` is an optional int32 tensor shaped [batch, queries]. Each
entry sets an inclusive logical lower bound. This handles packed resets
and Llama 4 chunk origins without expanding a square mask. It intersects
the sliding window, key mask and CSR-selected blocks. Empty rows default
to zero. Use `mean_empty=True` to match the uniform average of finite
additive masking in Llama 4. An entirely empty partition has zero mass.

The [paged variant](../src/coai/kernels/attention.py) partitions logical
offsets first, then translates each offset through the page table. It can
read shared pages and an incomplete final page. The page table is validated
before device reads. Storage has shape [pages, 2, KV heads, page size, width].
Use decoder widths from 1 through 256 and query heads divisible by KV heads.

Following [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
and [online softmax](https://arxiv.org/abs/1805.02867), one warp reduces a
logical subrange into its maximum, exponential sum and weighted numerator.
A second kernel rescales every nonempty partition to the global maximum
and divides once in FP32. No global score matrix or repeated KV heads are
needed. Temporary storage is 4 × batch × heads × queries × splits × (width + 2)
bytes when partitioning is active. The single-pass path needs no partials.

## Reproducible single-token measurements

The linked report used PyTorch 2.5.1+cu121, one request, 16 query heads,
four KV heads, width 64, FP16 data, 32-token pages and random inputs.
The numbers are median wall time in ms over 21 synchronized calls after
seven warmups. They include dispatch, page validation and temporary
allocation. The baseline is CoAI's own single-pass CUDA attention.

| Keys | Splits | Contiguous single | Contiguous selected | Paged single | Paged selected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4 | 0.940 | 0.665 | 1.056 | 0.692 |
| 2,048 | 16 | 2.136 | 0.431 | 3.020 | 0.925 |
| 8,192 | 32 | 10.859 | 0.668 | 13.950 | 0.971 |
| 16,384 | 32 | 23.344 | 0.963 | 28.017 | 2.241 |

The 128-key control uses one pass in both calls. Timing variation on a
laptop can be large. These measurements exclude prefill, projections, model
layers, token selection and network latency. They cannot predict service
throughput. Benchmark the actual batch shape on the target hardware.

The [model tests](../tests/models/test_decode_backends.py) check that the
merge kernel is actually launched during generation in nine text families.
They also compare semantic image prefixes, candidate continuation and all
visible KV slots for Llama 4, LLaVA, LLaVA-NeXT and LLaVA-NeXT-Video.
On the latter three, CUDA decoder selection leaves the bidirectional vision
encoder on SDPA. Other architectures such as MLA and recurrent state models
use their own operators.
