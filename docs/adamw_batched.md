# Bounded foreach AdamW for transformer projections

[CoAI implementation](../src/coai/optim/adaptive/adamw.py) · [Tests](../tests/optim/test_adamw_batched.py)

Use `backend="foreach"` to issue one PyTorch operation across several
small weights at a time. CoAI retains its own update rule, state and step
counters. The default `backend="torch"` continues to apply scalar updates.
The existing `backend="cuda"` still requires the fused CUDA kernel.

```python
import torch
from coai.optim import build_optimizer

model = torch.nn.Sequential(
    torch.nn.Linear(64, 128), torch.nn.SiLU(), torch.nn.Linear(128, 64)
)
opt = build_optimizer(model, "adamw", lr=3e-4, weight_decay=0.1,
                      backend="foreach", foreach_max_bytes=256 * 1024)
opt.zero_grad(set_to_none=True)
model(torch.randn(8, 64)).square().mean().backward()
opt.step()
```

## Choosing a budget

`foreach_max_bytes` is a positive integer, defaulting to 16 MiB. Set it
on `coai.optim.AdamW`, through the factory, or on individual parameter
groups. A batch holds at most 128 tensors. Before allocating scratch space
the optimizer charges the following bytes per element.

| Weight | Moment and denominator | FP32 gradient copy | Total charged |
| --- | --- | ---: | ---: |
| FP32 | FP32 | 0 | 4 |
| FP64 | FP64 | 0 | 8 |
| FP16 or BF16 | FP32 | 4 | 8 |

A 256 KiB budget fits sixteen 64 × 64 FP32 projections or eight FP16
projections. Only references are grouped across a model. Gradient promotion
happens inside one batch, and the optimizer releases the copies before
forming denominators. The budget conservatively counts both. It excludes
weights, original gradients, persistent moments, Python references,
allocator rounding and internal PyTorch workspace. An oversized matrix or
singleton uses the usual scalar workspace, which can exceed this limit.
For a model dominated by large matrices, expect few opportunities to batch.

Within each parameter group the optimizer partitions active weights by
device, dtype and number of observed gradients. Shapes may differ. Empty
or non-contiguous tensors take the scalar path. Shared weight storage,
unsupported devices, tensor subclasses or unavailable foreach operations
select the scalar path for the group. Sparse gradients still raise an error.
A failure after in-place writes is never retried as another update.

## Precision, unfreezing and restart

Decay acts on the weight before the bias-corrected update, following
[decoupled weight decay](https://arxiv.org/abs/1711.05101).
AMSGrad keeps a separate maximum of the uncorrected second moment.
On CPU, half-precision weights use scalar decay to preserve rounding.
For FP32 CUDA moments the divisor for bias correction rounds to FP32
before the reciprocal, matching the
[PyTorch scalar CUDA operation](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu).

A parameter with `grad is None` gets no decay, state allocation or step
increment. A zero gradient still counts. Clear stale gradients when
freezing. Weights already in the optimizer join their own step bucket as
soon as they receive gradients. The factory excludes frozen weights at
construction. After enabling gradients on an excluded block, add its
parameters once with `opt.add_param_group({"params": block.parameters(), "lr": 1e-5})`.
New groups inherit execution defaults and may override them.

CoAI checkpoints retain `step`, `first`, `second` and optional `maximum`.
Restore the same groups and parameter order, including any added groups.
As in [PyTorch optimizer state dictionaries](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.state_dict.html),
matching uses positions. The loader checks clocks and buffer shapes,
copies moments in the destination accumulation dtype and restores saved
learning rates, betas, epsilon, decay and AMSGrad. The receiving groups
choose the backend and budget. A legacy checkpoint can therefore opt in
on resume, and a foreach checkpoint can resume with scalar updates.
PyTorch's native AdamW uses different state keys.

```python
saved = opt.state_dict()
resumed = build_optimizer(model, "adamw", backend="torch")
resumed.load_state_dict(saved)
assert all(group["backend"] == "torch" for group in resumed.param_groups)
```

## Numerical checks

```powershell
$env:PYTHONPATH = 'src'
python -m pytest -p no:cacheprovider -q tests/optim/test_adamw_batched.py tests/kernels/test_adamw.py
```

The 12-step test uses changing, missing and zero gradients across two
groups with different rates and AMSGrad settings. It checks weights and
moments against scalar CoAI and
[PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
with `foreach=False`. For FP16 and BF16 the PyTorch reference uses FP32
parameters and moments, applies decay once in the weight dtype, then rounds
the updated weight back to its storage dtype before the next step. This
emulates CoAI's two rounding points. Using native half-precision PyTorch
moments would test a different precision policy.

On the two environments below, all four dtypes matched both references
exactly in this test. A separate 12-step AMSGrad check used the 56 matrices
below, a 256 KiB budget, fresh gradients and skipped every fourth matrix
on step five. For FP16, BF16 and FP32, the maximum absolute difference
from scalar CoAI was zero for weights, both moments and the AMSGrad
maximum on both devices. The relative L2 error against the cumulative
weight change was also zero. These are observations for the tested builds
and inputs. Different PyTorch kernels can round differently.

## Small optimizer-only measurement

Eight sets of four 64 × 64 attention projections and three gated MLP
projections (two 128 × 64 and one 64 × 128) give 327,680 FP32 weights.
The trial reuses fixed gradients, rotates the order of optimizers and
times one step at a time. It excludes forward, backward, initialization
and input generation. After five warmups, each column reports the median
and range of 21 wall-clock measurements in milliseconds. CUDA timing
includes synchronization. Extra peak allocation uses PyTorch's CUDA
allocator above the resident weights, gradients and initialized state.

| AdamW | CPU ms (range) | CUDA ms (range) | CUDA extra peak |
| --- | ---: | ---: | ---: |
| CoAI scalar | 14.251 (13.148–18.007) | 23.408 (8.041–32.103) | 32 KiB |
| CoAI foreach, 256 KiB | 10.495 (9.133–12.933) | 3.970 (1.684–5.434) | 256 KiB |
| CoAI foreach, 16 MiB | 9.102 (8.161–10.886) | 2.177 (1.135–3.593) | 1,280 KiB |
| PyTorch foreach | 10.456 (8.964–12.729) | 2.538 (1.785–4.394) | 1,280 KiB |

The CPU run used an Intel Core i7-12700H, one PyTorch thread and PyTorch
2.14.0+cpu. The GPU run used an NVIDIA GeForce RTX 3060 Laptop GPU and
PyTorch 2.5.1+cu121. At the end of the timed workload both CoAI foreach
settings matched scalar CoAI exactly. PyTorch's native foreach weights
differed from scalar CoAI by at most 1.49e-8 on CUDA and zero on CPU.
Timing varied substantially. These measurements cover only this synthetic
optimizer workload and do not estimate end-to-end training throughput.

### Reproduce the timing

Run this in each Python environment with `src` on `PYTHONPATH`. It
selects CUDA when available.

```python
from statistics import median
from time import perf_counter
import torch
from coai.optim import AdamW

torch.manual_seed(37)
torch.set_num_threads(1)
gpu = torch.cuda.is_available()
device = "cuda" if gpu else "cpu"
sync = torch.cuda.synchronize if gpu else lambda: None
print(torch.__version__, device)
shapes = ([(64, 64)] * 4 + [(128, 64)] * 2 + [(64, 128)]) * 8
weights = [torch.randn(s, device=device) * 0.02 for s in shapes]
grads = [torch.randn_like(p) * 0.003 for p in weights]
options = [
    ("scalar", AdamW, {}),
    ("256 KiB", AdamW, dict(backend="foreach", foreach_max_bytes=256 * 1024)),
    ("16 MiB", AdamW, dict(backend="foreach")),
    ("torch foreach", torch.optim.AdamW, dict(foreach=True)),
]
runs = []
for label, cls, kw in options:
    params = [torch.nn.Parameter(w.clone()) for w in weights]
    for p, g in zip(params, grads):
        p.grad = g
    opt = cls(params, lr=3e-4, weight_decay=0.01, **kw)
    runs.append((label, opt, [], []))

for i in range(26):
    for label, opt, times, peaks in runs[i % 4:] + runs[:i % 4]:
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
        start = perf_counter()
        opt.step()
        sync()
        ms = (perf_counter() - start) * 1000
        if i >= 5:
            times.append(ms)
            if gpu:
                peaks.append(torch.cuda.max_memory_allocated() - resident)
for label, opt, times, peaks in runs:
    print(label, "median ms", round(median(times), 4), "range", round(min(times),4),
          round(max(times),4), "extra peak KiB", max(peaks) / 1024 if gpu else "n/a")
    ref = runs[0][1].param_groups[0]["params"]
    print("max abs vs scalar", max(float((x.detach() - y.detach()).abs().max())
          for x, y in zip(ref, opt.param_groups[0]["params"])))
```
