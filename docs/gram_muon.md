# Gram Newton-Schulz for Muon and NorMuon

[Polar factor](../src/coai/optim/matrix/newton_schulz.py) · [Muon](../src/coai/optim/matrix/muon.py) · [NorMuon](../src/coai/optim/matrix/normuon.py) · [Training example](../examples/gram_muon.py)

The rectangular matrices in low-rank attention can dominate the work in
a Muon optimizer step. The optional Gram backend postpones products with
the long axis. It uses ordinary PyTorch operations on CPU and GPU. The
standard Newton-Schulz backend remains the default.

## Try it

```sh
coai-bench muon
python examples/gram_muon.py
python examples/gram_muon.py --optimizer normuon
```

The example trains a tiny randomly initialized Kimi K2 decoder, saves its
optimizer state in memory and checks the next update against a restored
copy. No model weights, compilation tools or network access are required.

```python
import torch
from coai.optim import build_optimizer, orthogonalize

model = torch.nn.Sequential(torch.nn.Linear(512, 64), torch.nn.LayerNorm(64))
opt = build_optimizer(model, "muon", ns_backend="gram", ns_restarts=(2,))
opt.zero_grad(set_to_none=True)
model(torch.randn(3, 512)).abs().mean().backward()
opt.step()

# Independent experts can also use the differentiable matrix operation.
experts = torch.randn(4, 64, 16, requires_grad=True)
polar = orthogonalize(experts, backend="gram")
polar.square().sum().backward()
assert torch.isfinite(experts.grad).all()
```

The optimizer accepts two-dimensional matrix parameters. The functional
operator also accepts batches of matrices with separate Frobenius norms.
The model factory keeps the existing AdamW fallback for embeddings, the
root output head and vector parameters. Select `"normuon"` to keep
NorMuon's row-wise second moment in the original output orientation.

Set `ns_backend="gram"` on either optimizer or a parameter group.
`ns_restarts` counts completed steps. Five iterations default to one reset
after iteration two. Use `ns_restarts=()` for a single uninterrupted segment
or `ns_restarts=(2, 4)` for three segments. Longer schedules default to
segments of two or three steps. Only a Gram group accepts nonempty resets.
A restored optimizer loads the saved policy. Checkpoints without these
options resume with the standard backend.

## Mathematics and precision

Transpose tall inputs to obtain X with m rows and n columns, m ≤ n. Divide
each matrix by max(‖X‖F, 1e-7) only once. CoAI retains the original quintic
coefficients in both implementations. Each step computes

```text
G = X Xᵀ
P = 3.4445 I − 4.775 G + 2.0315 G²
X_next = P X
```

With X implicit inside a segment, accumulate Q ← P Q starting from identity.
The next Gram matrix is P G Pᵀ. Only a restart or the final product must
form Q X. Each restart rebuilds G from the current rectangular iterate.
Keeping the small factors in memory reduces the number of long-axis
products, although extra square products can cost more for nearly square
matrices. No singular value is truncated. A finite iteration is an
approximation to a polar factor.

For a same-dtype FP32 or FP64 Muon step the last product writes directly
into the parameter with `addmm_`, including decay and the shape-dependent
learning rate. NorMuon first materializes the product for row statistics.
FP16/BF16 weights keep FP32 moments and compute the product in FP32 before
updating the weight. The backend disables autocast for the iteration but
respects PyTorch's configured FP32 matrix multiplication precision.
The two recurrences differ in rounding. Accumulating Q for many steps can
amplify errors in small singular directions. Test the target shape and
gradient distribution before dropping restarts.

## Reproduce the measurements

```sh
coai-bench muon --device cuda --rows 16384 --cols 512 --warmup 4 --repeats 13 --budget-mib 104
coai-bench muon --device cuda --rows 576 --cols 7168 --optimizer normuon --warmup 4 --repeats 13
```

The [Kimi K2 configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/ab29892994e1d5398c0016a995123972df193461/config.json)
gives 64 heads, 128 content-key channels, 128 value channels, 64 rotary
channels, latent rank 512 and width 7,168. The resulting
[MLA projections](../src/coai/models/language/kimi_k2/modeling_kimi_k2.py)
are 16,384 × 512 for KV expansion and 576 × 7,168 for KV compression.
We test each shape separately with random FP32 parameters, momentum and
gradients. These trials cover one matrix update. The [Kimi K2 report](https://arxiv.org/abs/2507.20534)
also describes MuonClip and large-scale training, both outside these trials.

### Measurements on an NVIDIA GeForce RTX 3060 Laptop GPU

A square control uses `coai-bench muon --device cuda --rows 512 --cols 512 --warmup 4 --repeats 13`.
All three runs used PyTorch 2.5.1+cu121 at the highest FP32 matmul precision.

| Optimizer and shape | Method | Restart after | Median ms | Extra peak MiB | Relative update error |
| --- | --- | --- | ---: | ---: | ---: |
| Muon 16,384 × 512 | standard | – | 24.38 | 162.00 | 2.69e-6 |
| Muon 16,384 × 512 | gram | 2 | 10.09 | 99.00 | 2.39e-6 |
| Muon 16,384 × 512 | gram | – | 6.55 | 69.00 | 2.51e-6 |
| NorMuon 576 × 7,168 | standard | – | 15.46 | 66.53 | 1.96e-6 |
| NorMuon 576 × 7,168 | gram | 2 | 8.09 | 48.00 | 1.66e-6 |
| NorMuon 576 × 7,168 | gram | – | 6.15 | 48.00 | 1.64e-6 |
| Muon 512 × 512 | standard | – | 4.04 | 7.00 | 1.58e-6 |
| Muon 512 × 512 | gram | 2 | 4.27 | 7.00 | 4.53e-6 |
| Muon 512 × 512 | gram | – | 2.44 | 7.00 | 8.80e-6 |

On the [tall matrix](benchmarks/muon-3060.json), Gram with one restart took
about 41% of the standard step time. The [wide NorMuon update](benchmarks/normuon-3060.json)
also benefited. On the [square control](benchmarks/muon-square-3060.json),
one restart increased latency slightly and saved no peak memory. Skipping
restarts was fastest here but gave the largest error on the square case.
Use the individual timings to assess variability. These results compare
the two full local implementations, including the final fused update in
Muon. They do not isolate an algorithm-only speedup.

## What the benchmark checks

Each candidate runs on an already initialized matrix with the same nonzero
optimizer state and gradient. Every repetition starts from the original
values. The CPU FP64 oracle applies the quintic directly as a polynomial
of the rectangular iterate. It independently computes momentum, Nesterov
mixing, decay, aspect-ratio scaling, and the NorMuon row correction.
The error scale is the size of the update after subtracting the decayed
initial parameter. This prevents a large initial weight from hiding a poor
approximation to the step.

A trial must pass both a relative L2 threshold of 2e-4 and a maximum absolute
threshold of 1e-3 times the reference peak plus 1e-8. This applies separately
to the update and each moment. The original gradient must be unchanged.
Failed or over-budget candidates remain visible but cannot win. The CLI
returns a failure status for a mismatch or when no candidate fits.

CUDA numbers use synchronized wall time, four warmups and thirteen timed
steps. The timer includes momentum, polynomial products, any row correction,
and parameter update. It excludes resetting inputs, reference evaluation,
model forward, gradient production and data loading. Extra allocation is
the PyTorch peak above resident weights, gradients and moment buffers.
For the 16,384 × 512 case these resident tensors alone take 96 MiB. The
budget filters results after measurement and cannot prevent allocation.

Pass `--rank 4` to stress nearly singular directions, and repeat
`--restarts` to compare schedules, for example `--restarts 2 --restarts 1,3 --restarts none`.
To contribute another device, add `--output my-device.json` to a command
and include the raw report with the full command and Git revision.

## References and scope

- [Gram Newton-Schulz, Zhang et al.](https://github.com/Dao-AILab/gram-newton-schulz/tree/e45d0aca7083cb275c9a303220c05c4abecd9187)
  describes the Gram recurrence and stabilization by restarting. CoAI
  implements the mathematics independently with PyTorch GEMMs. The original
  specialized Hopper and Blackwell kernels are outside this comparison.
- [Muon](https://github.com/KellerJordan/Muon), [Muon at LLM scale](https://arxiv.org/abs/2502.16982)
  and [NorMuon](https://arxiv.org/abs/2510.05491) motivate the optimizer
  rules. The original CoAI coefficients, normalization floor and group
  policies are retained.
- [Numerical tests](../tests/optim/test_gram_newton_schulz.py) also check an
  independent singular-value polynomial, first and second derivatives,
  non-contiguous batches, rank-deficient inputs, mixed precision, optimizer
  resume and a small Kimi K2 training step. None of these measurements
  establish convergence or speed over a full training run.
