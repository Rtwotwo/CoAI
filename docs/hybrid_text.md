# Qwen3.5 text decoders and memory-aware training

[🏠 CoAI](../README.md) · [🧪 Train and reload](../examples/chinese_decoders.py) · [📏 Loss report](benchmarks/linear-loss-3060.json)

## Run a training step

This example uses small random weights. The configuration classes default to
published text dimensions. Constructing a default model can require tens of GB.

```python
import torch
from coai import AutoModelForCausalLM, LinearCrossEntropyLoss, Qwen3_5TextConfig

config = Qwen3_5TextConfig(
    vocab_size=257, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=8, linear_value_head_dim=12,
)
model = AutoModelForCausalLM.from_config(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
ids = torch.randint(config.vocab_size, (2, 31))
labels = ids.clone()
labels[:, :4] = -100
loss = model.loss(ids, labels, loss_fn=LinearCrossEntropyLoss(16, 64))
loss.backward()
optimizer.step()

model.eval()
last, cache = model.prefill(ids, chunk_size=7)
scores, extended = model.decode(last.argmax(-1, keepdim=True), cache)
assert scores.shape == (2, 1, 257)
assert cache.length == 31 and extended.length == 32
```

For the sparse variant use `Qwen3_5MoeTextConfig` with the same arguments and
explicitly set `num_experts=4`, `num_experts_per_tok=2`, `moe_intermediate_size=32`
and `shared_expert_intermediate_size=48`. Set `output_router_logits=True` to add
the router auxiliary loss. See the [router guide](router_loss.md#select-model-behavior)
for the raw gate option, compatibility defaults and recomputation policy. Run `python examples/chinese_decoders.py` for both paths.

## How the two families share code

| Layer | Responsibility |
| --- | --- |
| [Rotary decoder](../src/coai/nn/rotary_decoder.py) | Validate inputs, apply causal visibility, manage request snapshots, save checkpoints and compute the shifted loss |
| [Qwen3.5 text](../src/coai/models/language/qwen3_5/modeling_qwen3_5.py) | Schedule the time mixers, use zero-centered RMSNorm, rotate a prefix of each Q/K head and apply the packed output gate |
| [Gated DeltaNet](../src/coai/nn/attention/linear/qwen.py) | Filter QKV causally, share key addresses across value heads and update a recurrent memory matrix |
| [Sparse extension](../src/coai/models/language/qwen3_5_moe/modeling_qwen3_5_moe.py) | Dispatch packed expert weights to selected rows, add the sigmoid-gated shared expert and report routing diagnostics |

The default period contains three linear layers and one full-attention layer.
An explicit `layer_types` sequence overrides this period. Choose
`delta_chunk_size=0` for the serial recurrence. A positive value uses the
triangular chunk solver. Use [`delta_chunks_per_batch`](attention_lab.md#batching-delta-solves)
to limit the number of systems solved together. Full attention stores grouped keys and values that
grow with the prompt. Linear attention stores a fixed-size matrix plus the
convolution history. The complete hybrid cache grows with sequence length.

Padding consumes physical cache slots. A recurrent layer skips masked rows
without shifting its history. For padded prompts pass the prompt mask to
`prefill`. During subsequent calls to `decode`, supply the full mask, including
the prefix, and the position IDs for the new tokens. A linear layer returns
`None` for attention probabilities. The reference MoE implementation
synchronizes segment sizes with the CPU during grouped dispatch.

## Choose a loss under a memory budget

```sh
coai-bench loss --device cuda --tokens 2048 --width 256 --vocab 32768 --budget-mib 72 --include-dense --output loss.json
```

The harness uses identical random FP32 features and weights for each candidate.
An independent CPU oracle differentiates native PyTorch cross entropy in row
batches. The CLI checks the scalar loss, feature gradients and weight gradients
before ranking candidates. Every report includes error bounds, raw timings,
seed, thread count, allocator peaks, software and device information.
Use `--tile 256x4096 --tile 1024x4096` to compare custom sizes. The CPU default
`coai-bench loss` checks correctness and latency without estimating GPU memory.

The budget filters recommendations based on measured extra allocations.
A trial can temporarily exceed the budget. Omit `--include-dense` to skip dense
when the score matrix alone is too large. A CUDA allocation failure disqualifies
the candidate. A failed numeric check or an empty feasible set produces a nonzero
exit status. Existing report files are protected against overwrite.

### One measured workload

[Raw report](benchmarks/linear-loss-3060.json) from an RTX 3060 Laptop GPU,
PyTorch 2.5.1+cu121, 2,048 tokens, 32,768 classes and width 256. The table uses
one warmup and five timed forward/backward steps per setting.

| Token rows × vocabulary columns | Extra peak MiB | Median ms | Fits 72 MiB |
| --- | ---: | ---: | --- |
| Native dense | 768.00 | 29.65 | No |
| 256 × 4096 | 38.05 | 168.24 | Yes |
| 1024 × 4096 | 50.07 | 59.31 | Yes |
| **2048 × 4096** | **66.10** | **52.51** | **Yes** |
| 128 × 32768 | 50.04 | 68.52 | Yes |

The native implementation was fastest overall. The selected configuration
minimized measured latency within the requested budget. Peak memory counts
PyTorch allocations above the live inputs and parameters, including gradients.
The CUDA context, allocator reservations, decoder, optimizer and dataset are
outside this measurement. Rerun on the target device with representative shapes.

### Apply the measured choice

```python
import json
from pathlib import Path
from coai import LinearCrossEntropyLoss

report = json.loads(Path("loss.json").read_text(encoding="utf-8"))
choice = report["recommendation"]
if choice is None:
    raise RuntimeError("No measured candidate fit the budget")
objective = None if choice["method"] == "dense" else LinearCrossEntropyLoss(*choice["tile"])
```

Pass `loss_fn=objective` to a supported decoder's `loss` method. The choice
only applies to the tested workload. For an external PyTorch model call
`coai.linear_cross_entropy(hidden, weight, targets, bias)` with already aligned
targets. For a plain linear language head, `objective.causal(hidden, head, labels)`
shifts the labels within each row. Use the dense path for projection adapters,
forward hooks, higher-order derivatives or downstream access to logits.

The [loss implementation](../src/coai/losses/linear.py) combines online
log-sum-exp with backward recomputation. It visits every class, accumulates
in FP32 or FP64 and supports label smoothing, squared log-partition penalties,
an optional logit soft cap and ignored labels. An entirely ignored batch
contributes a differentiable zero. Activations and weight gradients still
scale with their original dimensions. See [Cut Your Losses](https://arxiv.org/abs/2411.09009)
and [Online normalizer calculation](https://arxiv.org/abs/1805.02867).

## Load text from multimodal checkpoints

A developer with a checkpoint index can test its text layout **before downloading weights**.
With the optional weights extra installed, the first example also works completely offline.

```sh
python -m pip install -e ".[weights]"
python examples/qwen_text_checkpoint.py
python examples/qwen_text_checkpoint.py --public-index
```

The [offline example](../examples/qwen_text_checkpoint.py) builds a tiny checkpoint,
excludes the vision and multi-token prediction (MTP) tensors and deletes the temporary
archive. It checks exact logit equality and runs backpropagation on the restored model.
The optional second run reads only six pinned public JSON documents and returns a
machine-readable compatibility report. The counts below are tensor entries in each
index. They do not establish tensor shapes, dtypes, values or model quality.

| Official index | Shards with text / total | Text | Vision | MTP | Missing / unexpected |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/model.safetensors.index.json) | 4 / 4 | 427 | 333 | 15 | 0 / 0 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/model.safetensors.index.json) | 14 / 14 | 693 | 333 | 785 | 0 / 0 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/model.safetensors.index.json) | 18 / 18 | 851 | 333 | 15 | 0 / 0 |

The [27B configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)
uses the Qwen3.5 text schema. This result covers the index of that revision only.
All three layouts spread text across every shard. Selective loading saves space
for excluded parameters in memory. A local load still requires the full files.

### Check a local directory

```sh
coai-models inspect-text ./checkpoint --index-only
coai-models inspect-text ./checkpoint
```

- `--index-only` compares `config.json` and `model.safetensors.index.json` with
  an empty model on the PyTorch meta device. No SafeTensors dependency or weight
  file is required. The report leaves `parameter_bytes` unknown.
- The default reads all local SafeTensors headers and checks shard assignments,
  text shapes and dtypes. Use a single `model.safetensors` or an index with all
  its shards in the same directory. Files that resolve outside it are rejected.
  The exit status is nonzero for incompatible or malformed inputs.
- A successful check leaves the values unread. Loading rechecks the plan and
  compares redundant copies of tied parameters. On
  [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
  the enclosing config controls embedding sharing. Ignoring that flag would
  incorrectly merge the input and output matrices.

```python
from coai import AutoModelForCausalLM

path = "./checkpoint"
report = AutoModelForCausalLM.inspect_text_checkpoint(path)
if not report.compatible:
    raise ValueError(report)
print(report.parameter_bytes, report.text_shards)
model = AutoModelForCausalLM.from_multimodal_pretrained(
    path, device="cpu", max_parameter_bytes=20 << 30, max_slice_bytes=8 << 20,
)
```

The example rejects a model exceeding 20 GiB of unique text weights before reading
tensor data. It copies at most 8 MiB per source slice, even for wide embeddings or
3D MoE weights. The default slice limit is 64 MiB. The complete text model must
fit on the target CPU or CUDA device. Reserve separate space for file mappings,
allocator overhead, activations, KV cache, optimizer states and gradients.
Neither limit is a bound on process memory or peak device usage.

The [reader](../src/coai/models/language/qwen3_5/checkpoint_qwen3_5.py)
accepts FP32, BF16 and FP16 text weights in their stored precision. It skips
only recognized vision and MTP namespaces and never executes checkpoint code.
This path excludes quantized checkpoints, vision inference and MTP generation.
Use `from_pretrained` for ordinary text-only exports. To isolate just the
configuration, call `Qwen3_5TextConfig.from_text_config(container)` or the
corresponding MoE method.

[Transfer tests](../tests/models/test_text_checkpoint.py) intercept every source
slice with a 61-byte budget to force splits within rows. They check exact storage
contents, cache continuation, embedding sharing, budget rejection before the first
read and round trips through the regular text-only API. The pinned Transformers
tests also export tiny dense and MoE multimodal models into multiple shards and
compare text logits, training loss and parameter gradients after extraction.

## Reference scope and verification

The text configurations follow [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
and [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json).
The independent implementations are compared with the
[Transformers 5.5.4 dense](https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5)
and [sparse](https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5_moe)
text classes under the [upstream license](https://github.com/huggingface/transformers/blob/v5.5.4/LICENSE).

```sh
python -m pytest -q tests/losses tests/models/test_qwen35.py tests/models/test_text_checkpoint.py tests/harness/test_loss_benchmark.py
```

In a separate environment with PyTorch, run the pinned reference independently
of the repository's older Transformers reference suite.

```sh
python -m pip install -e ".[test,weights]" "transformers==5.5.4"
python -m pytest -q tests/models/test_qwen35_reference.py
```

The [reference tests](../tests/models/test_qwen35_reference.py) load small random
state dictionaries strictly and compare hidden states, logits, losses and
parameter gradients. Meta-device checks compare all text tensor names and
shapes at the published sizes without allocating model data.
