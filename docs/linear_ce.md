# CUDA linear cross entropy

Use this path for a bias-free training head when full vocabulary logits are too large.
The default score buffer holds 256 tokens by 4,096 classes in FP32 (4 MiB).

```python
import torch
from coai.ops.loss.linear_ce import linear_cross_entropy

# Run with NVIDIA CUDA. Each target is already aligned with one hidden vector.
hidden = torch.randn(2, 9, 64, device="cuda", requires_grad=True)
weight = torch.randn(257, 64, device="cuda", requires_grad=True)
targets = torch.randint(257, (2, 9), device="cuda")
loss = linear_cross_entropy(hidden, weight, targets, ignore_index=-100,
                            token_chunk_size=256, vocab_chunk_size=4096)
loss.backward()
```

Each hidden vector predicts the target at the same position. For next-token prediction,
pass `hidden[:, :-1]` and `targets[:, 1:]` before flattening. The public
`coai.linear_cross_entropy(..., backend="cuda")` selects the same kernel.
Use `coai.LinearCrossEntropyLoss(backend="cuda").causal(hidden, head, labels)`
to shift unaligned labels within each sequence. Leave the default PyTorch
backend in place for a bias term, smoothing, z-loss or a soft cap.

- Targets are int64. Ignoring a target skips that row and leaves every vocabulary class
  in the softmax. The default mean counts active rows only. `"sum"` returns their sum
  and `"none"` preserves the target shape with zeros at ignored positions. Empty or
  fully ignored batches give differentiable zeros.
- Hidden states and weights can independently use FP32, FP16 or BF16. Autocast is
  disabled for FP32 matmuls, which follow PyTorch's float32 matmul precision setting.
  Use `"highest"` for the comparisons below. Scores must be finite in FP32.
  The loss is FP32 and first-order gradients match their inputs' dtypes.
- Use the existing PyTorch loss for CPU, FP64, bias, label smoothing, soft caps,
  excluded classes or z-loss. Target compaction and validation synchronize with
  the host, so this entry point is unsuitable for CUDA graph capture.

## Memory and computation

PyTorch projects one tile at a time. A CUDA block uses the shared NVRTC reduction
primitives to update each row's maximum `m` and shifted exponential sum `s`.
When the maximum increases from `m_old` to `m`, the block multiplies the previous
mass by `exp(m_old - m)` before adding the new mass. The target score is kept until
the last tile, which writes `(m - target_score) + log(s)`. The subtraction comes
first to preserve small losses on top of large common offsets.

Forward saves two FP32 statistics per active row, the maximum and reciprocal mass,
alongside the inputs and active labels. Backward recomputes each projection and replaces
the scores in place with `upstream * (exp(score - m) / s - one_hot)`. Two matrix
products accumulate the requested hidden and weight gradients. No logits survive
between passes. See [online softmax](https://arxiv.org/abs/1805.02867) and
[Cut Cross-Entropy](https://arxiv.org/abs/2411.09009) for the underlying methods.

For `R` active rows per tile, `C` classes per tile and feature width `D`, each
pass reuses one `4 * R * C` byte score buffer. Low-precision inputs are promoted
by tile. Visiting all rows for each vocabulary slice keeps the FP32 weight-gradient
accumulator to `C * D` elements before rounding it once. Budget separately for
inputs, output gradients, an FP32 hidden-gradient accumulator, row metadata,
any reshaping or active-row copies, and library workspaces.

## Reproduce the RTX 3060 measurements

Run [the benchmark](../examples/linear_ce.py) from the repository root with CUDA
PyTorch. The dense comparison must also fit on the device.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
python examples/linear_ce.py
python examples/linear_ce.py --token-chunk-size 1024
python examples/linear_ce.py --dtype float16
python examples/linear_ce.py --dtype bfloat16
```

The benchmark uses seed 23, 2,048 active tokens, width 256 and 32,768 classes.
Each run measures seven synchronized forward + backward trials after three warmups.
The table reports the median of three run medians in ms and the maximum extra
allocation in MiB. Peak deltas include both gradients and exclude resident
inputs and allocator reserves. The script checks the loss and both gradients
against dense FP32 computation outside the timer.

NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB), PyTorch 2.5.1+cu121, CUDA 12.1,
float32 matmul precision `highest`.

| Input dtype | Tile | Dense ms / MiB | PyTorch tiled ms / MiB | CUDA ms / MiB |
| --- | --- | ---: | ---: | ---: |
| FP32 | 256 x 4096 | 29.17 / 768.00 | 215.98 / 38.05 | 110.84 / 38.04 |
| FP32 | 1024 x 4096 | 29.12 / 768.00 | 71.34 / 50.07 | 43.14 / 50.04 |
| FP16 | 256 x 4096 | 30.02 / 802.00 | 395.54 / 49.04 | 212.16 / 30.29 |
| BF16 | 256 x 4096 | 31.18 / 802.00 | 391.84 / 49.04 | 210.13 / 30.29 |

Dense was fastest on this workload. At 1024 x 4096 the CUDA path used 93.5% less
peak memory than dense and took about 40% less time than the PyTorch tiled path.
The shared Windows machine showed substantial timing variation. The three FP32
CUDA run medians ranged from 98.21 to 445.99 ms at 256 rows and 42.51 to
139.09 ms at 1024 rows. Peak allocations were stable.

At the default tile size the FP32 loss matched dense at displayed precision.
Maximum absolute gradient errors were 3.27e-10 for hidden states and 6.05e-9 for
weights. For FP16 and BF16 storage the largest absolute weight-gradient errors
were 9.54e-7 and 7.63e-6 respectively.
