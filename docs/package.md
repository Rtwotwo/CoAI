# CoAI

A PyTorch library for experimenting with language models, attention, routing,
optimization and policy learning. The distribution is named **coai-core**.
Import it as **coai**. Python 3.10 or later and PyTorch 2.2 or later are required.

## Installation

From a local checkout, run `python -m pip install .`.
Once a release is available on the package index, use

```sh
python -m pip install coai-core
```

The optional GPU paths include packed MXFP4 weights, routed GPT-OSS
experts, affine LayerNorm and AdamW updates. See the
[hardware and validation guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/packed.md)
for precision requirements, training examples and checkpoint coverage.

## Train a small decoder

```python
import torch
from coai import AutoModelForCausalLM, CoAIConfig
from coai.optim import build_optimizer

model = AutoModelForCausalLM.from_config(CoAIConfig(
    vocab_size=64, dim=32, heads=4, hidden_dim=64, layers=2,
    patterns=("window", "dense"), window=8,
))
optimizer = build_optimizer(model, "adamw", lr=0.0003)
tokens = torch.randint(64, (2, 12))
loss = model.loss(tokens)
loss.backward()
optimizer.step()
model.eval()
print(model.generate(tokens[:, :4], max_new_tokens=3).shape)
```

## Choose a model

Run `coai-models --series jepa` or `coai-models --series gpt --json` to
inspect the [algorithm lineages](https://github.com/Rtwotwo/CoAI/blob/main/docs/lineages.md).
Entries distinguish local models, shared algorithms and optional hosted APIs.


Use `coai-models --json` to inspect installed architectures. The
[checkpoint guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/checkpoint_families.md)
lists the tested text configurations for GPT-2, DeepSeek-V3, Gemma, Gemma 2, Llama, Mistral,
Mixtral, Qwen2 and dense Qwen3. Install the `weights` extra for both
single-file and sharded SafeTensors. Run
`coai-models --checkpoint-format safetensors` to list compatible families.
Use `coai-models --checkpoint-format native_safetensors` to find the twelve
[portable families](https://github.com/Rtwotwo/CoAI/blob/main/docs/modeling.md)
with CoAI tensor names.

- `CoAIConfig` and `GPT2Config` support autoregressive language modeling.
- `Mamba2Config` and `JambaConfig` provide recurrent and hybrid language models.
- `LLaDAConfig` supports iterative text infilling.
- `IJepaConfig` and `VJEPAConfig` support masked feature prediction with EMA teachers.
- `DiTConfig` supports image diffusion and rectified flow training.
- `VJEPAConfig` and `DreamerConfig` support video prediction and latent world modeling.
- `BertConfig` supports joint pretraining, classification, span extraction and multiple choice.
- `T5Config` supports conditional generation with a separate source encoder.
- `EncoderConfig`, `ViTConfig` and `ResNetConfig` provide feature backbones.
- `MoonViTConfig` encodes images and masked video clips into visual tokens.

Mix dense, compressed, block-sparse and recurrent layers with `CoAIConfig.patterns`.
The post-training modules include PPO, grouped policy updates with dynamic
sampling and pairwise preference losses. The evaluation CLI supports local
scoring, explicit SGLang endpoints and comparisons against saved reports.

All registered families support native CoAI configurations and local tensor checkpoints.
Users supply token IDs or continuous inputs. The package contains no pretrained
weights or tokenizers. A configuration initializes a model from scratch.

See the [source code](https://github.com/Rtwotwo/CoAI),
[runnable examples](https://github.com/Rtwotwo/CoAI/tree/main/examples) and
[architecture guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/architecture.md).
The `coai-eval` command evaluates local tokenized JSONL tasks. The
`coai-bench` command runs CPU references and optional CUDA kernel comparisons.
See the [runtime and training guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/accelerated.md)
for NVRTC requirements, supported dtypes and continuous-control examples.
