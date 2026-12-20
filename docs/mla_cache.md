# Compressed MLA caches for DeepSeek-V3 and Kimi K2

A single GPU often spends more space on the prompt than on new tokens. CoAI
can keep one normalized latent and one rotated key per token in each MLA
layer. The model uses the original projection weights to read that history.

[📐 Tensor implementation](../src/coai/nn/attention/latent.py) · [🧠 Decoder](../src/coai/models/language/deepseek_v3/modeling_deepseek_v3.py) · [🌙 Kimi K2](../src/coai/models/language/kimi_k2/modeling_kimi_k2.py) · [🧪 Numerical tests](../tests/models/test_mla_cache.py) · [📏 Benchmark](../src/coai/harness/mla_benchmark.py)

## Try it without a checkpoint

```sh
python -m pip install -e .
python examples/mla_cache.py
coai-bench mla --length 257 --batch 2 --suffix 3
```

The [branching example](../examples/mla_cache.py) prefills a 128-token
prompt in four chunks, forks it into two requests and checks both continuations
against full recomputation. The CLI uses a tiny synthetic layer by default.
It requires no tokenizer, network access or external weights.

To reuse an existing CoAI DeepSeek-V3 or Kimi K2 configuration, set
`mla_cache="latent"` before constructing the model. For an already allocated
small model the following example checks compatibility with its state dict.

```python
from dataclasses import replace
from coai import AutoModelForCausalLM

cfg = replace(model.config, mla_cache="latent")
compact = AutoModelForCausalLM.from_config(cfg)
compact.load_state_dict(model.state_dict(), strict=True)
compact.eval()
_, snapshot = compact.prefill(prompt, chunk_size=64)
scores, child = compact.decode(suffix, snapshot)
print(snapshot.nbytes, child.nbytes)
```

A large checkpoint should be loaded once with the selected configuration.
The cache policy adds no parameters. Old configurations default to
`"expanded"`. The policy is saved with the CoAI configuration. Cache-free
training continues to use the ordinary expansion. Snapshots belong to the
model that created them. Rebuild them after changing models or weights.

## What changes in the math

Let **H** be head count, **C** content width, **P** rotary width, **V** value
width and **R** KV rank. For each head, split the bias-free up projection into
a key matrix `K [C,R]` and a value matrix `V_up [V,R]`. Write `z` for a
normalized latent, `p` for a shared rotated key, and `(q, r)` for a query.

- The expanded score uses `q · (K z) + r · p`. The compact read computes
  `(Kᵀ q) · z + r · p`. Apply the original scale, including any YaRN
  correction, and causal and padding masks.
- For probabilities `a`, use `V_up (Σ a_i z_i)`. Moving the linear projection
  outside the sum permits one common history for all heads.
- A packed layer snapshot has shape `[batch, 1, tokens, R + P]`. Grouping
  queries by head in the contraction avoids replicating the history over H.
  The code preserves gradients across a prefix when using `inspect` with
  autograd enabled. Inference helpers `decode` and `prefill` disable gradients.

| Geometry | Expanded elements per token and layer | Compact elements | Ratio |
| --- | ---: | ---: | ---: |
| DeepSeek-V3 | 128 × (128 + 64 + 128) = 40,960 | 512 + 64 = 576 | 71.11× |
| Kimi K2 | 64 × (128 + 64 + 128) = 20,480 | 512 + 64 = 576 | 35.56× |

These ratios apply to the logical KV payload alone. For other configurations
compare `H × (C + P + V)` with `R + P` first. Reordering the arithmetic
changes rounding. The expanded and compact paths use the same checkpoint
tensor names. A numerical difference can also change top-k routing when
experts have nearly equal scores.

## One measured append

The following runs used an NVIDIA GeForce RTX 3060 Laptop GPU, PyTorch
2.5.1+cu121 and eager attention. Each trial appends one token to a resident
prefix for one request. Each profile instantiates one random-weight attention
module with the family's full projection dimensions, including width 7,168,
query rank 1,536, KV rank 512 and the output projection. The module uses the
CoAI family's positional configuration. Timings exclude feed-forward layers,
routing, sampling, model loading, prefix construction and phase generation.

| Profile and raw samples | Prefix tokens | Cache MiB, expanded → latent | Prefix plus append peak MiB | Median ms | Latent relative L2 error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DeepSeek-V3 FP32](benchmarks/mla-v3-3060.json) | 2,048 | 320 → 4.50 | 646.07 → 13.36 | 7.96 → 5.73 | 1.01e-6 |
| [Kimi K2 BF16](benchmarks/mla-k2-3060.json) | 2,048 | 80 → 2.25 | 161.32 → 5.85 | 4.40 → 4.24 | 7.17e-3 |
| [DeepSeek-V3 FP32](benchmarks/mla-short-3060.json) | 32 | 5 → 0.0703 | 10.38 → 0.86 | 4.53 → 4.96 | 7.91e-7 |

The **short prefix was slower** with compression. For short histories the
extra query projection and value read can outweigh saved memory traffic.
The two long runs use different precisions. Compare representations within
one row. These single-device samples establish neither full-model throughput
nor a universal transition point.

```sh
coai-bench mla --family deepseek_v3 --length 2048 --device cuda --warmup 5 --repeats 15 --budget-mib 64
coai-bench mla --family kimi_k2 --length 2048 --device cuda --dtype bfloat16 --warmup 5 --repeats 15 --budget-mib 64
coai-bench mla --family deepseek_v3 --length 32 --device cuda --warmup 5 --repeats 15
```

Each measurement reuses an identical contiguous prefix, takes five warmups
and records 15 synchronized wall timings. The measured append includes
projection, concatenating the old and new cache, attention and output
projection. Peak bytes use PyTorch allocated memory on the selected CUDA
device. `working_bytes` adds the resident cache to the peak increase over the
pre-append baseline. It includes the new snapshot and transient activations.
Weights, input buffers, allocator reserves and other processes are excluded.
CPU runs report logical bytes and timing only. A budget filters results
after measurement and cannot prevent out-of-memory errors during setup.

The reference projects keys and values in 128-token blocks, updating the
running maximum, mass and weighted sum in FP32. Its memory is independent
of the number of prefix tiles for fixed batch and suffix sizes, apart from
input storage. Both measured layouts must meet relative L2 and maximum
absolute error checks. The latter scales with the reference maximum
amplitude, floored at 1e-6. Tolerances are 2e-5 for FP32, 0.005 for FP16
and 0.04 for BF16, including parameter rounding. Only successful in-budget
measurements can be recommended.

For another device add `--output my-mla.json` with a fresh filename and
share the exact command, commit and raw output. Try `--backend sdpa`,
different suffix lengths or a short prompt as a control. The benchmark
retains failures and out-of-budget samples in the report.

## Native CUDA read

Use [the native CUDA path](mla_cuda.md) with `mla_cache="latent_cuda"`
to avoid materializing per-head probability matrices. It keeps the same
packed snapshot, supports first derivatives and requires zero dropout and
disabled attention diagnostics. Compare all three implementations using
`coai-bench mla --device cuda --include-cuda`.

## Limits and validation

- The compressed path expects an ordinary bias-free linear KV up projection.
  Merge adapters or keep the expanded path for wrapped, quantized or hooked
  projections. The conversion does not unpack FP8 checkpoints.
- A full prefill still has quadratic attention work. Use chunked prefill for
  long prompts. The eager path materializes scores. The SDPA path can
  materialize a head-specific mask for a multi-token suffix. Explicit
  attention maps on the portable path use eager math. Dynamic snapshots copy history on append.
- A padded suffix supplies the complete attention mask and the new position
  IDs. The branch API duplicates selected rows. Discarding a child leaves
  its parent available for another continuation.
- The tests cover unequal key/value widths, masked rows, arbitrary shared
  widths, FP64 finite differences, projection gradients through history,
  FP16/BF16 CUDA continuations and local checkpoint round trips. The optional
  Transformers 4.57.3 comparison uses synthetic configurations.

## Sources

The independent implementation follows [DeepSeek-V2 section 2.1.1](https://arxiv.org/abs/2405.04434),
the [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) and
[DeepSeek's MIT-licensed inference implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py).
The shapes are traceable to the [V3 configuration](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json)
and [Kimi K2 configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/ab29892994e1d5398c0016a995123972df193461/config.json).
See the [Kimi K2 report](https://arxiv.org/abs/2507.20534) for model context.
No pretrained weights are bundled.
