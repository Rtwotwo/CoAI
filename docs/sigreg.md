# SIGReg for JEPA training

[JEPA training](gpt_jepa.md) · [Loss](../src/coai/losses/sigreg.py) · [CUDA kernels](../src/coai/kernels/cuda/sigreg.cu) · [Raw measurements](benchmarks/sigreg-3060.json)

A sliced Gaussian regularizer can dominate the memory of a small visual
predictor. For 4 time steps, 128 observations, 1,024 projections and 16
positive frequencies, a single FP32 phase tensor consumes 32 MiB. Eager
autograd also needs temporary gradients. The CUDA path directly sums each
projection's sine and cosine values and recomputes their derivatives in
registers. It never stores the full phase tensor for first-order training.

## Run the comparison

```sh
coai-bench sigreg
coai-bench sigreg --device cuda --samples 128 --populations 4 --width 192 --projections 1024 --points 17 --tile 64 --tile 256 --tile 1024 --warmup 3 --repeats 9 --budget-mib 8
```

The first command is a CPU correctness check. The second tests a synthetic
LeWM-shaped workload with an 8 MiB limit on **extra allocated tensor memory**.
Add `--output my-device.json` to save a new report. Include the command,
Git revision and JSON in a hardware contribution. The budget filters results
after measurement. It cannot prevent an allocation attempt. An out-of-memory
trial or a mismatched gradient is never recommended.

On one NVIDIA GeForce RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121, all nine
candidates agreed with the independent complex128 CPU reference. The largest
absolute feature-gradient discrepancy was below 2.81e-10 for these inputs.

| Backend | Projections per tile | Extra peak MiB | Median ms |
| --- | ---: | ---: | ---: |
| torch | 64 | 41.24 | 48.00 |
| recompute | 64 | 11.47 | 60.99 |
| cuda | 64 | 4.06 | 53.30 |
| torch | 256 | 65.19 | 13.77 |
| recompute | 256 | 35.25 | 13.42 |
| cuda | 256 | 4.26 | 12.06 |
| torch | 1024 | 161.00 | 6.45 |
| recompute | 1024 | 131.25 | 8.29 |
| cuda | 1024 | 7.01 | 7.70 |

At the full projection width, CUDA saved 95.6% of peak allocation and took
about 19% longer than eager PyTorch on this run. A smaller tile can reduce
the peak further, at the cost of more launches. Check the individual times
in the report before extrapolating from a laptop GPU.

The benchmark starts with resident FP32 features and fixed random directions.
It times normalization, projection, the mean statistic across populations and
the feature backward pass. CUDA synchronization brackets each measurement.
The extra peak includes output gradients and temporaries after resetting
leaf gradients. It excludes allocator reserves, the driver, resident inputs,
model layers and optimizer state. Each candidate runs three warmups and nine
timed repetitions in the GPU command. The CPU oracle runs outside the timer.
It integrates a signed 33-point grid using complex exponentials and checks
the maximum absolute gradient error as well as the scalar loss. See the
[benchmark code](../src/coai/harness/sigreg_benchmark.py) for tolerances.

## Use the loss without a model

```python
import torch
from coai.losses import sigreg_batches

# Two independent views of one population of 23 examples.
x = torch.randn(2, 23, 16, requires_grad=True)
directions = torch.randn(16, 32)
per_view = sigreg_batches(
    x.split((7, 16), dim=1), directions=directions,
    quadrature="epps_pulley", backend="recompute", chunk_size=8,
)
per_view.mean().backward()
assert per_view.shape == (2,) and torch.isfinite(x.grad).all()
```

Use `sigreg(x, ...)` for a single tensor of shape `[..., N, D]`. Leading axes
index independent populations. The same normalized directions apply to all
populations and microbatches. Supplying directions fixes the sketch and
keeps its gradient. Otherwise a call samples one Gaussian matrix with the
optional device-local generator. Microbatches may differ in N only.

For each projection y, compute the empirical characteristic function
`phi(t) = sum(exp(i t y)) / N` over all sample chunks. Square the difference
from `g(t) = exp(-t² / 2)` **after** combining the sums. Multiply by the
Gaussian window, integrate, multiply by N and average over projections.
Averaging per-chunk penalties changes both the objective and the gradient.
There is no implicit cross-process reduction.

## Choose the numerical contract

| Setting | Behavior |
| --- | --- |
| `quadrature="legacy"` | CoAI model and loss default. Integrate 17 signed points from −5 to 5. An odd point count of at least 3 is required. |
| `quadrature="epps_pulley"` | Benchmark default. Use 17 nonnegative knots from 0 to 3 and mirror the weights. The zero term vanishes. The last positive knot has half weight. At least 2 points are required. |
| `backend="torch"` | CoAI default. Native differentiable phase operations. |
| `backend="recompute"` | Save projected samples and reconstruct phases in backward. Smaller tiles bound temporary tensors. |
| `backend="cuda"` | NVIDIA FP32 moment reduction and first derivative with the current stream and NVRTC. Higher derivatives use PyTorch for the VJP. Explicit requests fail on unsupported devices. |

Changing quadrature changes the loss. Compare backends with the same grid.
The projection and accumulation use FP32 for FP16 and BF16 inputs. One
shared cast per input lets the gradients from all tiles add before rounding
back to the input dtype. Double-precision features need a PyTorch backend.
See [gradient and stream tests](../tests/losses/test_sigreg.py).

## Configure a model

```python
from coai import LeWMConfig

config = LeWMConfig(
    projections=1024, sigreg_weight=0.09,
    sigreg_quadrature="epps_pulley", sigreg_backend="recompute",
    sigreg_chunk_size=64,
)
```

LeJEPA, LeWM, LeWAM and H-JEPA expose these three new `sigreg_*` options.
They preserve their own view, time and hierarchy reductions. Old configs
load with `torch`, `legacy` and a tile size of 64. No parameter keys change.
For the measured full-width CUDA path set `sigreg_backend="cuda"` and
`sigreg_chunk_size=1024`. Select a portable backend before training a CUDA
configuration on CPU. Changing the grid is optional even on CUDA.

## Evidence and scope

The implementation derives the statistic from [LeJEPA](https://arxiv.org/abs/2511.08544)
and checks the grid against [the Epps-Pulley module](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/univariate/epps_pulley.py)
and [LeWM SIGReg](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py).
The [LeWM training configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/lewm.yaml)
specifies batch size 128, history 3, one predicted step, 192 embedding
channels, 1,024 directions, 17 knots and coefficient 0.09. CoAI retains
its earlier LeWM coefficient of 0.1 unless explicitly overridden.
The [LeWM paper](https://arxiv.org/abs/2603.19312) describes the full training
setup. This benchmark covers the regularizer alone on synthetic features.
It establishes numerical agreement and one device's allocation trade-off.
It does not measure representation quality, simulator outcomes or end-to-end
training throughput.
