# Train masked diffusion language models on a memory budget

[Loss implementation](../src/coai/losses/denoising.py) · [Training example](../examples/masked_diffusion.py) · [Benchmark](../src/coai/harness/denoising_benchmark.py) · [Gradient checks](../tests/losses/test_denoising.py)

LLaDA predicts the token at the corrupted position. For a vocabulary of size
V and a batch of N token positions, a dense output layer would form N × V
logits even if only K positions contribute to the objective. Gather those K
rows before the projection. When K × V still exceeds the memory budget,
stream rows and vocabulary columns with the [shared cross entropy](../src/coai/losses/linear.py).
The complete sequence still passes through the backbone.

## Replay a training step

```sh
python examples/masked_diffusion.py
coai-bench denoise
```

The example saves the corruption RNG state, compares the loss and every
model gradient with the original training path and takes one optimizer step.
Run it with `--device cuda` on a GPU. The benchmark uses synthetic tensors
and requires no model weights or tokenizer.

```python
import torch
from coai import AutoModelForMaskedLM, LLaDAConfig
from coai.losses import MaskedDiffusionLoss

config = LLaDAConfig(257, 256, dim=32, heads=4, kv_heads=2, hidden_dim=64, layers=1)
model = AutoModelForMaskedLM.from_config(config)
tokens = torch.randint(256, (2, 13))
eligible = torch.arange(13)[None, :] >= torch.tensor([[2], [5]])
objective = MaskedDiffusionLoss(token_chunk_size=8, vocab_chunk_size=64)
output = model.training_objective(tokens, eligible=eligible, projection_loss=objective)
output.loss.backward()
```

- Keep `projection_loss=None` for the existing model path. Checkpoints and
  default generation behavior are unchanged. The policy owns no parameters.
- Use `MaskedDiffusionLoss()` for a single selected-row projection. This is
  the first option to try if masked logits fit comfortably.
- Set `vocab_chunk_size` to enable projection tiles. `token_chunk_size`
  caps the selected rows in each product. Smaller tiles trade temporary
  memory for more launches. The full output weight and its gradient still
  determine a lower bound on training memory.
- To use an existing encoder, call the policy with `hidden` of shape
  [B, T, D], a plain linear layer or [V, D] weight, clean labels, the sampled
  mask and the inclusion probabilities. Heads with custom hooks need the
  original model path. The tiled path supports first derivatives and
  promotes FP16/BF16 projections to FP32. The untiled path follows PyTorch
  autocast for projection, so mixed-precision results can differ.

## Keep the training distribution intact

Let S be the sampled corruptions, A the set of eligible positions before
sampling, and p the probability of masking each position. The estimator is

```text
sum over b of [sum over j in S_b of CE(b,j) / p(b,j)] / |A_b| / B
```

An example with no sampled positions contributes a differentiable zero.
Normalizing by the number actually sampled or forcing one corruption
would change the estimator. Probabilities may be [B] or [B, T] and must
lie in (0, 1] on eligible tokens. Gradients through probabilities hold
the sampled set fixed. The original LLaDA caller detaches its probabilities.

| Family | Eligible positions | Output classes |
| --- | --- | --- |
| [LLaDA](../src/coai/models/diffusion_models/llada/modeling_llada.py) | Valid completion positions. Prompts remain visible. | All V classes, including the reserved mask in the normalization |
| [BD3-LM](../src/coai/models/diffusion_models/bd3lm/modeling_bd3lm.py) | All clean tokens, with corruption time expanded from blocks including the final partial block | All classes except the absorbing mask |

`linear_cross_entropy(..., excluded_index=i)` skips class i in the online
log partition, smoothed labels, z-loss and backward pass. It splits a
vocabulary tile at i, so a tile consisting of only the removed class is
never normalized. Retained labels keep their original IDs. In contrast,
`ignore_index` drops whole training positions. The excluded projection row
has zero output gradient and can still receive input gradients when the
weight is tied to an embedding. These semantics are tested against an
oracle that deletes a physical row and renumbers every remaining label.

## Reproduce the measurements

```sh
coai-bench denoise --device cuda --family llada --tokens 1024 --batch 4 --width 128 --vocab 126464 --mask-id 126336 --probability 0.125 --tile 128x8192 --tile 256x32768 --include-dense --budget-mib 82 --warmup 3 --repeats 9
coai-bench denoise --device cuda --family bd3lm --tokens 1024 --batch 4 --width 128 --vocab 50258 --mask-id 50257 --probability 0.5 --tile 128x4096 --tile 256x16384 --include-dense --budget-mib 48 --warmup 3 --repeats 9
```

Both runs use 4 sequences, 1,024 total positions, synthetic FP32 features of
width 128, a shared corruption draw, three warmups and nine timed repetitions.
The [LLaDA-8B-Instruct configuration](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/blob/6059b30c9531767ce47e0ca6a8161a6bb0c67693/config.json)
supplies the vocabulary size 126,464 and mask ID 126,336. Its actual width is
4,096. The BD3-LM trial uses a synthetic vocabulary of 50,258 and reserves
the final ID. The benchmark uses a fixed probability throughout each batch.
Training also supports per-sequence and per-block probabilities.

### RTX 3060 Laptop GPU, PyTorch 2.5.1+cu121

| Family | Selected tokens | Projection | Extra peak MiB | Median ms |
| --- | ---: | --- | ---: | ---: |
| LLaDA | 128 | dense | 1482.00 | 42.01 |
| LLaDA | 128 | selected | 185.32 | 7.29 |
| LLaDA | 128 | 128 × 8192 | 65.89 | 34.17 |
| LLaDA | 128 | 128 × 32768 | 77.89 | 14.60 |
| BD3-LM | 516 | dense | 588.96 | 18.53 |
| BD3-LM | 516 | selected | 297.19 | 11.34 |
| BD3-LM | 516 | 128 × 4096 | 27.07 | 136.49 |
| BD3-LM | 516 | 256 × 16384 | 41.07 | 28.78 |

On this device, selected rows with an untiled vocabulary were fastest in
both trials. Under the stated memory limits the recommended tiles were
128 × 32,768 for [LLaDA](benchmarks/llada-3060.json) and 256 × 16,384 for
[BD3-LM](benchmarks/bd3lm-3060.json). All eight candidates passed. Across
these runs the maximum absolute errors were below 3.23e-7 for the loss,
1.22e-8 for features' gradients and 1.58e-8 for the projection gradient.

The dense baseline projects all tokens, then computes an unshifted loss
with ignored clean labels. The selected baseline matches BD3-LM's existing
strategy for the output layer. Only the tiled path also limits how many
vocabulary columns are live at a time. Tile sizes in reports are clipped to
the actual number of selected rows. Smaller tiles can be slower due to extra
kernel launches and recomputing logits in backward.

The independent CPU reference uses FP64, a physically reduced vocabulary
for BD3-LM, native log-softmax and autograd. A configuration must match the
loss, input gradient and projection gradient before it can be recommended.
A CUDA trial measures synchronized forward and backward passes including
the output and feature gradients, with the inputs already resident. The
peak counter measures extra tensor allocations. Model layers, optimizer
state, reserved allocator blocks and generation are outside this measurement.
Timing includes selection and validation on the optimized paths. A requested
budget filters measured candidates. It cannot prevent a trial allocation.
Use `--include-dense` only when the untiled baselines are safe to attempt.

To contribute results, append `--output my-device.json` and include the raw
report, command and source revision. Run on an idle device. Compare the same
mask draw and dimensions before drawing conclusions about speed.

## Sources and scope

- [LLaDA](https://arxiv.org/abs/2502.09992) and its [training guidelines](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/GUIDELINES.md)
  specify unshifted masked supervision, inverse probability weighting and
  response-length normalization.
- [Block Diffusion](https://arxiv.org/abs/2503.09573) and its [reference implementation](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/diffusion.py)
  specify an absorbing mask. CoAI keeps its original uniform block times.
- [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009) motivates streaming
  large vocabulary projections. CoAI computes gradients for every retained
  class with its own PyTorch implementation.

This comparison covers the local mathematical objective and the two CoAI
model integrations on random weights. It does not establish compatibility
with official pretrained checkpoints or end-to-end training speed.
