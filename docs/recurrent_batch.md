# Grouping recurrent requests by visible length

[RecurrentBatch](../src/coai/nn/attention/linear/ragged.py) runs Gated DeltaNet
once per distinct positive suffix length. A zero-valued token would still
change the [causal filter and decay](https://arxiv.org/abs/2412.06464).
Compaction removes hidden columns before projection and scatters outputs
back to their original positions. A paused stream retains its convolution
history and FP32 matrix. Requests never share matrix state.

The text, MoE text and multimodal Qwen3.5 decoders reuse the index plan
across all recurrent layers, including backward recomputation. Full attention
keeps the original physical key mask. Planning reads the length vector on the
host once. Uniform dense inputs bypass compaction. Batches with almost
all distinct lengths can still make one call per row.

## Reproduce the trade-off

```sh
python tools/benchmark_recurrent_batch.py --device cuda
python tools/benchmark_recurrent_batch.py --device cuda --training
python -m pytest -q tests/nn/test_recurrent_batch.py
```

The [benchmark](../tools/benchmark_recurrent_batch.py) runs one small FP32
Qwen3.5 layer on a 16 × 64 × 64 tensor. Four rows each have 16, 32, 48
or 64 visible tokens. Both paths use the same random weights and return
the full convolution and matrix states. Grouped timing includes planning.
The training measurement runs a mean-square loss and backward, with no
optimizer step. It verifies all gradients before timing. The row loop
reproduces the earlier single-request implementation.

| Mode | Row loop median | Grouped median | Row loop peak extra bytes | Grouped peak extra bytes |
| --- | ---: | ---: | ---: | ---: |
| Forward | 122.09 ms | 30.84 ms | 609,792 | 1,264,640 |
| Forward and backward | 410.88 ms | 101.10 ms | 5,317,632 | 5,008,896 |

[Raw samples](benchmarks/recurrent-batch-3060.json) are from an RTX 3060
Laptop GPU with PyTorch 2.5.1+cu121, three warmups and 12 synchronized
wall-clock samples per path. Memory is peak PyTorch allocated bytes above
the post-warmup baseline. The maximum output difference was 1.81e-6.
The grouped forward holds more working data at once. Results apply only
to this microbenchmark and include Python dispatch time.

## Parameter policies

The [optimizer factory](../src/coai/optim/factory.py) supports per-module
absolute learning rates for visual, text and draft towers. A narrower
module path overrides its parent. Shared tensors are updated once.
Conflicting rates on tied aliases, unknown paths and policies matching
no trainable parameters fail before the first update. Freeze parameters
before making groups, then reconstruct the same policies before reloading
optimizer state.

Muon and NorMuon exclude tied and untied vocabulary projections from
matrix orthogonalization. Existing optimizer checkpoints created with an
untied head in the matrix group can resume with `legacy_matrix_heads=True`. A native
model checkpoint remains loadable. For AdamW see the
[bounded foreach guide](adamw_batched.md) and the
[training example](../examples/qwen3_5_vl.py).
