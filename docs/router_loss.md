# MoE router loss on one device

[🏠 CoAI](../README.md) · [🧮 Loss](../src/coai/losses/routing.py) · [📏 Benchmark](../src/coai/harness/ops/router_benchmark.py) · [🧪 Tests](../tests/losses/test_routing.py)

## Compare implementations on your hardware

```sh
coai-bench router
coai-bench router --device cuda --tokens 512 --layers 40 --experts 256 --top-k 8 --tile 128 --tile 512 --warmup 3 --repeats 9 --output router-512.json
coai-bench router --device cuda --tokens 4096 --layers 40 --experts 256 --top-k 8 --tile 512 --tile 4096 --budget-mib 164 --warmup 3 --repeats 9 --output router-4096.json
```

The first command runs a small CPU comparison. The CUDA commands use the
[Qwen3.5-35B-A3B text configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json)
for the layer count, expert count and number of selected experts. The inputs
are synthetic FP32 gate scores with a mild expert preference. No weights,
tokenizer or model download are needed. Set `OMP_NUM_THREADS=1` and
`MKL_NUM_THREADS=1` to match the recorded CPU thread settings.

### Results on one RTX 3060 Laptop GPU

These measurements cover a scalar balancing loss and gradients for all
input scores. They exclude the gate projection, expert computation, optimizer,
base model and resident scores. Each row reports the median synchronized
wall time of nine trials after three warmups. The peak is the largest
increase in PyTorch CUDA allocated bytes over each trial's starting value,
including score gradients. Reserved memory and total process usage differ.

| Path | [512 rows/layer](benchmarks/router-512-3060.json) peak | Median | [4,096 rows/layer](benchmarks/router-4096-3060.json) peak | Median |
| --- | ---: | ---: | ---: | ---: |
| Former dense one-hot | 521.25 MiB | 8.57 ms | Skipped | — |
| Layerwise, native backward | 21.00 MiB | 18.51 ms | 168.25 MiB | 29.51 ms |
| Compact, pooled scores | 60.00 MiB | 4.07 ms | 480.00 MiB | 28.52 ms |
| Recompute, 128 rows | 20.38 MiB | 113.56 ms | — | — |
| Recompute, 512 rows | 21.51 MiB | 39.53 ms | 161.51 MiB | 231.39 ms |
| Recompute, 4,096 rows | — | — | 172.02 MiB | 41.31 ms |

For 512 rows, the default compact implementation cut the measured peak by
88.5% and took about half the time of the former one-hot path. For 4,096
rows, the integer one-hot tensor alone would consume 2,560 MiB, so the
benchmark skipped it. Only 512-row recomputation passed the illustrative
164 MiB budget. It ran substantially slower than the larger tile. With
160 MiB of returned score gradients alone, smaller tiles have limited room
to reduce that peak. These are operator results on one system.

- `--dense-limit-mib` skips the old path if its estimated integer one-hot
  allocation exceeds the limit. Zero disables that path. Other allocations
  can still exceed the limit.
- `--budget-mib` filters completed trials by observed CUDA peak. Trial
  allocations may exceed it. The JSON keeps skipped, mismatched, over-budget
  and out-of-memory trials. Only correct, eligible trials can be recommended.
- `--padding N` excludes the last N rows per layer. `tokens_per_second`
  counts valid layer rows. The layerwise candidate illustrates native
  autograd and serves as a benchmark baseline.
- A CPU FP64 oracle counts assignments with `bincount` on raw scores and
  differentiates each layer against the global load with native autograd.
  Each measured method is checked on the final trial. FP32 ties can change
  membership near a top-k boundary. The benchmark leaves mismatches visible.
  In both reports the largest absolute gradient error was below 2.2e-11.

To contribute a run, include the emitted JSON, exact command, source revision
and GPU driver. Use a quiet device. Keep non-winning results for comparison.

## Use the loss in a training loop

```python
import torch
from coai import router_load_balancing_loss

scores = tuple(torch.randn(12, 8, requires_grad=True) for _ in range(3))
mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1]])
aux = router_load_balancing_loss(scores, 2, mask, token_chunk_size=5)
(0.001 * aux).backward()
assert all(s.grad[~mask.flatten().bool()].count_nonzero() == 0 for s in scores)
```

For N valid layer rows and E experts, let C be the vector of integer top-k
assignment counts and P the sum of the full expert probability vectors.
The loss is `E * dot(C / N, P / N)`. Count slots before dividing by N. Layers
share a global histogram, so their individual imbalances can cancel.
The [Switch Transformer objective](https://arxiv.org/abs/2101.03961)
uses one selected expert. In the top-k extension a uniform router has
loss k. `normalize_top_k=True` divides by k. Recorded assignments can be
passed as `expert_indices` to respect an external dispatcher's tie breaks.

The assignment histogram is piecewise constant. All experts receive the
softmax gradient through P. For one row with probability vector p and
adjoint g on P, the score gradient is `p * (g - dot(p, g))`. Padded rows
contribute zero, even with nonfinite padded scores. A fully padded batch
raises an error. FP16 and BF16 scores use FP32 reductions. The primitive
also supports FP64 for gradient checks. It performs no cross-rank reduction.

The compact default pools scores across layers and scatters into E integer
counters. It never constructs a tensor with shape [N, k, E]. A positive
`token_chunk_size` keeps layers separate and recomputes softmax tiles during
backward. The first-order backward saves the original score references and
mask, with no retained dense probability matrix. Higher-order differentiation
may retain additional intermediate tensors.

## Select model behavior

- **Qwen3.5 MoE** and **Mixtral** use this loss when `output_router_logits=True`.
  Set `router_token_chunk_size` on the config to enable recomputation in both
  the standard and [tiled language-head](hybrid_text.md) training paths.
  The model applies `router_aux_loss_coef` once.
- **Qwen3.5 MoE** defaults to `router_score_mode="probabilities"` to preserve
  existing CoAI checkpoints and the observed [Transformers 5.5.4](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)
  behavior. Applying softmax inside the loss normalizes the recorded
  probabilities again. Set `router_score_mode="logits"` to expose the raw
  gate output and use one softmax, following the
  [upstream router at cf82933](https://github.com/huggingface/transformers/blob/cf82933a315976907510084fbd937499f5341c7a/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py).
  This changes the auxiliary objective and gate gradients while preserving
  expert dispatch and inference logits. The newer contract was checked
  against captured local gate outputs and an independent dense calculation.
  The pinned 5.5.4 suite checks the original mode against Transformers.
- **GPT-OSS** keeps its existing `routing_balance(routes)` diagnostics.
  It reuses recorded expert IDs and averages across slots. Pass
  `token_chunk_size` for recomputation. No term is silently added to its
  training loss.
