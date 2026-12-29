# Diagnosing LoopVL attention precision

[Harness](../src/coai/harness/attn/attention_precision.py) · [Tests](../tests/harness/test_attention_precision.py) · [LoopVL and recurrent depth](recurrent_depth.md)

Use this diagnostic when shared-prefix scoring and explicit cache forks
give different scores. It measures the full scoring error, then isolates
the attention calculation at each logical layer. The tiny model has random
weights. Its rankings say nothing about pretrained answer quality or speed.

## Run the diagnostic

From a checkout in PowerShell, run the CPU FP32 case with one thread.

```powershell
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "1"
python -m coai.harness.attn.attention_precision --output precision-cpu.json
python -m pytest -q tests/harness/test_attention_precision.py
```

With the command installed, run the same case or select a BF16-capable GPU.

```powershell
coai-bench precision --device cpu --dtype float32
coai-bench precision --device cuda --dtype bfloat16 --output precision-bf16.json
```

The CLI prints JSON to stdout. `--output` also writes a new UTF-8 file and
refuses to replace an existing one. Exit code zero means the diagnostic ran.
Inspect both `passed` fields to decide whether the scores meet the original
tolerances. A BF16 mismatch is useful evidence even when the winners agree.

For a Python comparison, reduce the tile size to split the eight-column
padded prefix across four tiles.

```python
from coai.harness.attn.attention_precision import benchmark_attention_precision

report = benchmark_attention_precision(tile_size=2, choices=3, answer_length=4, seed=19)
print(report["default_backend"]["passed"], report["math_backend"]["passed"])
print(report["first_divergence"]["shared_vs_default_sdpa"])
for backend, metrics in report["logits"].items():
    print(backend, metrics["max_abs"], metrics["winners"])
```

The defaults reproduce the workload of the standalone diagnostic at
`51a7b7e`. Two prompts contain the token pairs `[12, 3]` and `[2, 17]`.
Only the first receives a synthetic 8 × 12 RGB image. Its six visual tokens
leave the second row with six left-padding positions. Seed 19 generates
three four-token candidates per prompt. On CUDA, BF16 casts the vision
encoder and language model while keeping the projector, gate and anchor
in FP32. Both dtypes use the preset's BF16 rotary frequency rounding.

Choose CPU FP32, CUDA FP32 or CUDA BF16. The seed is an unsigned 64-bit
integer. Use 1–16 choices and 2–128 tokens per answer. The first token
comes from prefill, so two tokens are needed to exercise branch attention.
The dense FP64 replay copies each prefix and uses quadratic attention
storage. These limits bound its working size. `tile_size` defaults to 128
and accepts integers from 1 to 2,147,483,647.

## Read the report

1. **Full scoring.** `default_backend` and `math_backend` are independent
   [MultimodalHarness.verify](../src/coai/harness/vlm/multimodal.py) runs.
   Each compares explicit forks and shared scoring with teacher forcing,
   including vision and prompt recomputation. They keep the harness defaults
   for chunking and tiling, the winner check, and `atol=rtol=1e-5`.
2. **Continuation logits.** In each of `logits.default_sdpa` and
   `logits.math_sdpa`, both continuations start from the same prefill.
   Each backend makes a fresh cache because its settings affect the prompt.
   All choices run together with the requested shared tile size.
   `max_abs` compares the full vocabulary after each of the first
   `answer_length - 1` inputs. `max_abs_by_token` starts at zero because
   both paths use the same initial logits. The nested `first_divergence`
   identifies the first zero-based answer position with different logits
   or returns `null` for an exact match. `max_log_prob_error` and `max_sum_error`
   compare the selected token scores and their sequence sums in FP32.
   `sums` includes the first token scored from the prompt. `winners` gives
   the zero-based choice with the highest sum per row.
3. **Attention replay.** `layer_differences` follows the default run's
   shared branch through 16 logical slots. Temporary hooks on this model
   capture its projections. Every replay applies the same rotary phases,
   prefix K/V, padding and causal visibility to all paths. Each query sees
   the valid prefix and its own answer through the current position.
   The dense paths materialize that history independently for each choice.
   No replay result feeds the next layer.
4. **First divergence.** `shared`, `default_sdpa` and `math_sdpa` measure
   the maximum absolute error against one math SDPA result computed in
   FP64 and rounded to the measured dtype. `unrounded_max_abs` retains
   the errors against FP64 before rounding. `shared_vs_default_sdpa` and
   `shared_vs_math_sdpa` compare kernel outputs directly before gating.
   For each rounded or pairwise metric, `first_divergence` gives the first
   zero-based slot with any nonzero difference, or `null` for exact
   agreement. A nonzero difference can still satisfy the score tolerances.

The FP64 reference covers attention on the actual projected inputs.
It cannot recover rounding from earlier projections or establish the
accuracy of a full FP64 model. Default SDPA follows the caller's enabled
backends and PyTorch dispatch. The math runs scope backend selection to
a context manager. For reproducible experiments, run in a dedicated
process to avoid concurrent changes to backend flags or CPU random state.

## RTX 3060 Laptop GPU reproduction

The [BF16 trace](benchmarks/loopvl-precision-3060.json) used random tiny
weights on PyTorch 2.5.1+cu121. All candidate winners agreed. The largest
absolute difference in shared token log probabilities was 0.03214645
under default dispatch and zero with math SDPA. The default run **failed**
the configured tolerance. The first different attention output between
shared and default was slot 0. With math SDPA it was slot 6, despite
agreement on the final scores. Backend agreement on one batch cannot
establish a bound for other prompts, hardware or trained weights.

## Sources

- [Hydragen shared-prefix decomposition](https://arxiv.org/abs/2402.05099)
- [LoopVL reference runtime](https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin)
- [PyTorch scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch SDPA backend selection](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)
