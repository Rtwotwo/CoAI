# Loop Transformer training

How much of the training peak comes from retaining activations across
visits, and how much comes from projecting the vocabulary? The
[experiment](../src/coai/harness/lm/loop_training.py) crosses two
checkpointing settings with three loss backends. Every row includes the
embedding, all transformer layers, the language head and parameter gradients.
The [head-only benchmark](linear_ce.md) isolates a different part of training.

## Reproduce the run

```sh
python examples/loop_training.py --device cuda --tokens 512 --width 128 --vocab 16384 --depths 2 4 --warmup 2 --repeats 5
```

Run `python examples/loop_training.py` for a smaller CPU comparison.
The dense reference must fit in memory. With an installed checkout the
[example](../examples/loop_training.py) prints all timing samples as JSON.
Keep the device idle when comparing latency.

- One FP32 sequence has 513 tokens and 512 supervised transitions.
  Fix parameters, input IDs and Huginn noise across policies at each depth.
- [Huginn](huginn.md) differentiates through every visit. Activation
  checkpointing recomputes the core once per iteration in backward.
  [Ouro](ouro.md) uses the entropy-regularized pretraining objective and
  checkpoints individual layers. All visits contribute to training.
- Reset parameter gradients before timing. Synchronize the selected GPU
  before and after forward and backward. Exclude the optimizer update,
  input generation and gradient comparisons. Peak bytes count extra
  PyTorch allocations above the resident inputs and parameters.
- Compare each loss and every parameter gradient with dense training
  without checkpointing at the same depth. The reference gradients stay
  on the CPU. Every run must pass these checks before producing a report.

## Measurements

[Raw samples and errors](benchmarks/loop-training-3060.json) were collected
on an RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121. Entries report
maximum extra allocation in MiB followed by median wall time in ms.
Both bounded backends use 256 × 4,096 score tiles.

| Model | Steps | Checkpoint | Dense MiB / ms | Tiled MiB / ms | CUDA MiB / ms |
| --- | ---: | --- | ---: | ---: | ---: |
| Huginn | 2 | Off | 141.39 / 72.99 | 57.66 / 89.89 | 57.65 / 125.92 |
| Huginn | 2 | On | 112.77 / 153.41 | 35.10 / 171.23 | 35.10 / 171.45 |
| Huginn | 4 | Off | 170.52 / 155.71 | 86.79 / 193.55 | 86.78 / 176.46 |
| Huginn | 4 | On | 113.27 / 231.76 | 35.60 / 249.23 | 35.60 / 234.35 |
| Ouro | 2 | Off | 155.52 / 101.48 | 48.04 / 124.51 | 48.03 / 80.56 |
| Ouro | 2 | On | 130.40 / 114.36 | 22.92 / 156.37 | 22.91 / 117.26 |
| Ouro | 4 | Off | 246.68 / 218.89 | 75.69 / 209.92 | 75.68 / 163.02 |
| Ouro | 4 | On | 196.44 / 264.69 | 25.44 / 347.20 | 25.44 / 335.62 |

At four steps the combination of checkpointing and CUDA tiles reduced
extra allocations by 79.1% for Huginn and 89.7% for Ouro relative to
dense training without recomputation. The PyTorch tiled path had almost
the same memory footprint. Recomputing activations increased median
time in both four-step CUDA runs. The largest absolute parameter gradient
difference across the 24 runs was below 7e-8. This shared-device run
establishes the memory trade-off for these small models. Latency varies
with load, and production training includes additional optimizer state.
