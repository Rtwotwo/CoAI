# Weight storage, adaptation and preference optimization

For activation-aware INT4, second-order compensation and scaled FP8, see
the [calibration guide](systems.md#calibration-and-fp8).

## Transformation order

1. Load or initialize the base model. Keep an independent full-precision copy
   if you need to return to the original weights.
2. Optionally use `quantize_linears` before creating the optimizer. Freeze an
   independent reference policy after quantization if the training objective
   needs a baseline with the same initial numerical behavior.
3. Attach adapters using `add_adapters`. Inspect the returned paths. Only exact
   module names or dot-delimited suffixes match. Tied parameters and custom
   linear subclasses such as the expert router are not rewritten.
4. Create the optimizer **after** injection. The helper freezes all base
   parameters and clears prior gradients. Only adapter tensors remain trainable.
5. After training, `merge_adapters` replaces each wrapped projection by a new
   frozen floating-point projection. Unwrapped quantized layers stay quantized.
   Discard existing optimizers and caches after model surgery.

```python
from coai import CausalLM, DecoderConfig
from coai.tuning import add_adapters, merge_adapters, quantize_linears
from coai.optim import build_optimizer

model = CausalLM(DecoderConfig(128, dim=64, hidden_dim=128, layers=2, heads=4))
quantize_linears(model, bits=4, group_size=32)
paths = add_adapters(model, targets=("query", "value"), method="dora", rank=4, alpha=8)
optimizer = build_optimizer(model, "adafactor", lr=1e-3, weight_decay=0.0)
print(paths)
```

A fused QKV projection named `qkv` will not match `query`. Choose paths for
your architecture; targeting a name such as `up` may hit both FFNs and latent
attention. Checkpoint loading requires the same model construction, target
paths, rank, adapter settings and quantization layout as saving. Keep this
configuration alongside a state dict.

## Arithmetic

Each quantization group is a contiguous interval within one output row.
INT4 uses signed codes from -7 to 7 with two nibbles per byte; INT8 uses
-127 to 127. The final partial group is padded and cropped after reconstruction.
Scales are separate per group. This is symmetric weight-only storage, not NF4,
an integer matrix multiplication kernel or a claim about end-to-end speed.
Very small layers can grow due to padding and scale overhead.

LoRA evaluates two low-rank projections and adds their scaled product.
`rank_stabilized=True` changes the denominator from rank to its square root.
DoRA learns row magnitudes separately, with a detached direction norm. The
DoRA path, merging and direct weight readers materialize the effective matrix.

Adafactor stores row and column second moments for each matrix, and a full
second moment for a scalar or vector. The last two dimensions are factored.
The external scheduler controls the learning rate. `relative_scale=True`
also scales the update by the current parameter RMS. This implementation
does not add first-moment momentum or an implicit warmup schedule.

## Pairwise alignment

[preference_tuning.py](../examples/preference_tuning.py) trains on synthetic
paired completions. Mask positions align directly to the token ID matrices;
the scorer shifts once internally. Chosen and rejected rows share the same
prompt. Each response is one contiguous span. Use valid IDs in padding slots.

| Method | Score reduction | Reference | Objective |
| --- | --- | --- | --- |
| DPO | Sum of selected log probabilities | Required | Logistic preference loss with optional label smoothing |
| IPO | Per-response mean | Required | Square distance from a target gap of 1 / (2 beta) |
| SimPO | Per-response mean | None | Logistic preference loss with a scaled target margin |

Use a fixed reference model outside the optimizer. Scores are computed in
one concatenated batch per model. The returned margin and accuracy are
detached diagnostics, not independent rewards. The toy example demonstrates
parameter updates, not generalization or model quality.

## Design references

- [DoRA](https://arxiv.org/abs/2402.09353) and [Adafactor](https://arxiv.org/abs/1804.04235)
- [DPO](https://arxiv.org/abs/2305.18290), [IPO objective](https://github.com/huggingface/trl/blob/main/docs/source/dpo_trainer.md)
  and [SimPO](https://arxiv.org/abs/2405.14734)
