# CUDA operators, training and evaluation

Run [the offline example](../examples/algorithm_systems.py) from a checkout.
It uses synthetic batches, trains small networks and exercises inference
without downloading a checkpoint.

```sh
python -m pip install -e ".[weights]"
python examples/algorithm_systems.py
python examples/algorithm_systems.py --device cuda
```

See [packed inference and reference-ViT training](packed.md) for the MXFP4
format, Tensor Core dispatch, LayerNorm backward and offline SM120a checks.

For multiple answers to one visual prompt, the [split-KV decoder](branch_decode.md#single-token-cuda-backend)
accepts different private lengths, strided prompts and mixed rotary precision.
The CUDA path is opt-in and requires no host compiler.

## Select an execution path

The default PyTorch path works on CPU. Native kernels require a CUDA build
of PyTorch, a compatible NVIDIA driver and [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html).
Check `torch.cuda.is_available()` and `torch.version.cuda` in the same Python
environment as the installed wheel. If NVRTC is missing, install the runtime
compiler matching that CUDA build.

The [runtime](../src/coai/kernels/cuda/runtime.py) compiles packaged CUDA C++
on the first native call, caches modules in process and launches work on the
current PyTorch stream. Explicit CUDA requests surface errors. Use
`backend="torch"` to debug against the reference. Native floating inputs can
use FP32, FP16 or BF16 on supported devices. Keep operands on one device.

| Entry point | CUDA contract |
| --- | --- |
| `gated_activation` | SiLU or tanh-approximated GELU multiplied by an up projection, first derivatives for both inputs |
| `fused_add_rms_norm` | Returns the rounded residual and the normalized result, first derivatives for both paths and the channel gain |
| `rotary_pairs` | Partial or full rotation, adjacent pairs or split halves, input gradient with fixed phases |
| `token_cross_entropy` | Aligned int64 labels, ignore index -100, first derivative for logits, zero loss for an all-ignored batch |
| [`cuda_mla_read`](mla_cuda.md) | Packed latent attention, optional split-KV reduction, first derivatives for addresses and shared memory |
| `grouped_causal_attention` | Forward inference with online softmax, optional window, soft cap and sparse block layout |
| `paged_causal_attention` | Forward inference with a logical page table and physical key and value storage |
| `cuda_delta_scan` | Forward recurrent KDA or Gated DeltaNet inference with FP32 state and a fresh snapshot |
| `coai.optim.AdamW` | Contiguous parameters, FP32 moments, optional AMSGrad maximum, in-place updates |

```python
import torch
from coai.kernels import fused_add_rms_norm, gated_activation, token_cross_entropy

backend = "cuda" if torch.cuda.is_available() else "torch"
device = "cuda" if backend == "cuda" else "cpu"
gate = torch.randn(4, 32, device=device, requires_grad=True)
up = torch.randn_like(gate, requires_grad=True)
gain = torch.ones(32, device=device, requires_grad=True)
hidden = gated_activation(gate, up, backend=backend)
residual, scores = fused_add_rms_norm(hidden, up, gain, backend=backend)
labels = torch.tensor([0, 2, -100, 7], device=device)
loss = token_cross_entropy(scores, labels, backend=backend)
(loss + residual.square().mean()).backward()
assert all(torch.isfinite(t.grad).all() for t in (gate, up, gain))
```

## Attention and decoder correctness

See the [family map](../src/coai/nn/attention/README.md) for the linear and sparse
implementations. The `kda` and `gdn` benchmark cases time the recurrence on
already projected inputs. The PyTorch reference performs a Python loop over
tokens. The native kernel runs the suffix in one launch. These measurements
exclude projection, convolution, normalization, gating and output projection.

For DeepSeek-V3 and Kimi K2, `mla_cache="latent_cuda"` uses an online
kernel for cached reads, including first derivatives. Compare its memory
and latency with [the CUDA MLA benchmark](mla_cuda.md).

Use the PyTorch training path for grouped attention gradients. For inference, choose
`attention_backend="cuda"` with Gemma, Gemma 2, Llama, Mistral, Mixtral, Qwen2
or Qwen3, call `eval()` and disable gradients. See the
[Gemma 2 architecture](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/gemma2)
and the [checkpoint guide](checkpoint_families.md) for configuration details.

[BlockSparseAttention and SinkWindowAttention](../src/coai/nn/attention/streaming.py)
provide differentiable paths. The former selects visible blocks. The latter
retains a fixed prefix alongside recent keys and values. Inspect
[the streaming tests](../tests/nn/test_streaming_blocks.py) for causal
isolation, cache forks and gradient comparisons.

Use `coai.harness.verify_decoder(model, ids, oracle=reference)` with identical
weights to check the full sequence, chunked prefill and two continuations
after a fork. For tokenized datasets, run
`coai-eval --suite examples/suite.jsonl --backend checked`. This compares
cached scores and greedy token choices against recomputation before
aggregation. See [the case format](harness.md).

## Measure kernels

```sh
coai-bench --device cuda --dtype float16 --length 256 --width 64 --warmup 5 --repeats 30 --output first.json
coai-bench --device cuda --dtype float16 --length 256 --width 64 --warmup 5 --repeats 30 --baseline first.json --limit 0.15 --output next.json
```

Each output path must be new. The [benchmark](../src/coai/harness/benchmark/__init__.py)
validates output shape, dtype, finiteness and numerical agreement before
timing. It records raw samples, median, p95 and maximum absolute errors.
CUDA events exclude initial compilation and input generation. CPU runs time
only the reference. Baseline comparisons require matching device, environment,
settings and operator sets. A median regression above the limit yields a
nonzero exit status.

The GQA and sparse cases use one sequence, eight query heads and two KV
heads. The sparse case selects 16-token blocks. Its eager reference expands
a dense mask. The paged case decodes one token with reversed physical pages.
These timings describe individual calls against CoAI's eager implementation.
They do not establish throughput against FlashAttention or a serving engine.

## Representation learning and diffusion

- [I-JEPA](https://arxiv.org/abs/2301.08243) uses disjoint context and target
  patches with a frozen moving-average teacher. The [JEPA harness](../src/coai/models/jepa/harness.py)
  supports image and video batches, microbatch accumulation, teacher momentum
  scheduling and checkpointed mask sampling.
- The [action-conditioned video predictor](../src/coai/models/jepa/vjepa/modeling_vjepa.py)
  follows the latent prediction approach of [V-JEPA 2](https://arxiv.org/abs/2506.09985).
  It ranks candidate action sequences by their predicted distance to goal
  features. This is a local implementation with its own parameter layout.
- [DiT](https://arxiv.org/abs/2212.09748) accepts image or latent grids via
  `AutoModelForImageGeneration`. Train a noise, clean-sample or velocity
  target and sample with [DDPM](https://arxiv.org/abs/2006.11239) or
  [DDIM](https://arxiv.org/abs/2010.02502). The flow objective uses Euler
  or Heun integration. See [the model](../src/coai/models/diffusion_models/dit/modeling_dit.py)
  and [schedules](../src/coai/components/diffusion/schedules.py) for guidance,
  inpainting and loss weighting.

## Reinforcement learning and optimizers

The [continuous control trainer](../src/coai/rl/control/trainer.py) accepts
`sac`, `td3`, `td3_bc` and `iql`. Use [SAC](https://arxiv.org/abs/1812.05905)
for entropy-regularized updates or TD3 for delayed actor updates. For
offline data, [TD3+BC](https://arxiv.org/abs/2106.06860) regularizes the
policy toward logged actions and [IQL](https://arxiv.org/abs/2110.06169)
uses expectile value regression and advantage-weighted policy fitting.

Pass the true final observation for a time-limit truncation. The
[replay builder](../src/coai/rl/control/replay.py) stops n-step accumulation
at either boundary and preserves bootstrap value at truncations. Replay
updates track slot versions so an old sample cannot change a replacement's
priority. See the example's `control` function for a complete training loop.

For token policies see [policy optimization](policy.md). The optimizer
factory also accepts `adabelief`, `yogi`, `lamb` and `shampoo`. Blocked
Shampoo computes two-sided preconditioners. Account for matrix statistics
when choosing block sizes. See [the optimizer tests](../tests/optim/test_preconditioners.py)
for restart and numerical checks.
