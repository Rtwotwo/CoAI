<h1 align="center">
  <img src="docs/assets/coai-wordmark.svg" width="420" alt="CoAI">
</h1>

<p align="center">
  <strong>Core AI algorithms in PyTorch, organized by field.</strong>
</p>

<p align="center">
  Find a model, import a single algorithm, or follow a paper from its equations to a working example.
</p>

<p align="center">
  <img alt="CoAI Core 0.15.0" src="https://img.shields.io/badge/CoAI_Core-0.15.0-244C66?style=flat-square">
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.2 or newer" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="MIT license" src="https://img.shields.io/badge/License-MIT-23856D?style=flat-square">
</p>

<p align="center">
  <a href="#installation">📦 Install</a> &nbsp;·&nbsp;
  <a href="#quickstart">⚡ Quickstart</a> &nbsp;·&nbsp;
  <a href="#model-families">🗂️ Model families</a> &nbsp;·&nbsp;
  <a href="#algorithms">🔬 Algorithms</a> &nbsp;·&nbsp;
  <a href="examples/README.md">🧪 Examples</a> &nbsp;·&nbsp;
  <a href="docs/quickstart.zh-CN.md">🇨🇳 中文指南</a>
</p>

---

**CoAI** brings together implementations of widely used AI models and the algorithms
behind them. You can train a vision transformer, reuse a reinforcement learning
objective in your own loop, or compare two attention mechanisms on the same inputs.
The goal is to make each method easy to **find, run and update** as research evolves.

Start with the [🗺️ model index](docs/modeling.md#implementation-map) for a complete
architecture, the [🧬 research index](docs/lineages.md) for a paper and its Python
entry point, or the [🧪 examples](examples/README.md) for an experiment you can run.

## Installation

From a checkout with Python 3.10+ and PyTorch 2.2+, install the editable package.

```sh
python -m pip install -e .
coai-models --list-domains
```

The distribution is `coai-core`. Import it as `coai`. Use `python -m pip install .`
for a regular install or `python -m pip install -e ".[weights]"` for SafeTensors.
With an editable install, pull updates with `git pull --ff-only` and restart
your Python session. Reinstall if dependencies or command-line entry points change.
The examples below run on CPU with synthetic inputs and require no weight downloads.

## Quickstart

### Train an image classifier

Use the task factory to attach a classification head to a small ViT.
The input batch contains two RGB images and the model returns ten logits per image.

```python
import torch
from coai import AutoModelForImageClassification, ViTConfig
from coai.optim import AdamW

config = ViTConfig(
    image_size=32, patch_size=8, num_labels=10,
    dim=64, heads=4, layers=2, hidden_dim=128,
)
model = AutoModelForImageClassification.from_config(config)
optimizer = AdamW(model.parameters(), lr=3e-4)
logits = model(torch.randn(2, 3, 32, 32))
loss = torch.nn.functional.cross_entropy(logits, torch.tensor([3, 7]))
loss.backward()
optimizer.step()
print(logits.shape)  # torch.Size([2, 10])
```

### Reuse a policy estimator

Each row holds three rewards for one prompt. A leave-one-out baseline compares
each response with the mean reward of the other two responses.

```python
import torch
from coai.rl import relative_advantages

rewards = torch.tensor([[1., 2., 3.], [4., 4., 4.]])
advantages = relative_advantages(rewards, baseline="leave_one_out")
assert advantages.tolist() == [[-1.5, 0.0, 1.5], [0.0, 0.0, 0.0]]
```

<details>
<summary>📝 Train, save and reload a language model</summary>

The two layers use windowed and dense attention. The language model shifts
the token targets internally. Use a fresh output directory for each run.

```python
import torch
from coai import AutoModelForCausalLM, CoAIConfig
from coai.optim import AdamW

config = CoAIConfig(
    vocab_size=64, dim=32, heads=4, kv_heads=2, hidden_dim=64,
    layers=2, patterns=("window", "dense"), window=8,
)
model = AutoModelForCausalLM.from_config(config)
tokens = torch.randint(64, (2, 16))
optimizer = AdamW(model.parameters(), lr=3e-4)
model.loss(tokens).backward()
optimizer.step()

model.eval().save_pretrained("runs/tiny-coai")
restored = AutoModelForCausalLM.from_pretrained("runs/tiny-coai").eval()
torch.testing.assert_close(restored(tokens), model(tokens))
```

Check cached decoding against a full forward pass on the bundled evaluation cases.

```sh
coai-eval --model runs/tiny-coai --suite examples/suite.jsonl --backend checked
```

</details>

## Model families

Each family lives in `src/coai/models/<domain>/<family>/` alongside its configuration.
For example, [🧩 ViT](src/coai/models/computer_vision/vit) now lives under
`computer_vision`. Earlier Python imports still work. Update any scripts that
open source files by path using the [🗂️ directory guide](docs/architecture.md).

Use the input or mechanism filters to find related models across fields.
For example, `--modality video` finds
video encoders, multimodal predictors and world models.

| Field | What you can do | Selected implementations |
| --- | --- | --- |
| [📚 Language](src/coai/models/language) | Encode text, generate tokens or train a sparse decoder | BERT, T5, GPT, Llama, Qwen, DeepSeek-V3, Mixtral |
| [🌊 Sequence modeling](src/coai/models/sequence_modeling) | Compare attention, recurrent states and hybrid stacks | Encoder, Mamba-2, Jamba |
| [🖼️ Computer vision](src/coai/models/computer_vision) | Classify images or turn frames into visual tokens | ResNet, ViT, MoonViT |
| [🎧 Multimodal learning](src/coai/models/multimodal_learning) | Align audio and video or retrieve text from visual inputs | MJEPA, VL-JEPA |
| [🧩 Self-supervised learning](src/coai/models/self_supervised) | Predict missing regions, learn from multiple views or model procedures | I-JEPA, LeJEPA, V-JEPA, V-JEPA 2.1, P-JEPA |
| [🎨 Diffusion and flow](src/coai/models/diffusion_models) | Fill text spans or generate images by denoising or flow integration | LLaDA, BD3-LM, DiT, JiT |
| [🌍 World models](src/coai/models/world_models) | Imagine latent trajectories and plan over multiple timescales | Dreamer, H-JEPA |

```sh
coai-models --domain computer_vision --task image_classification
coai-models --modality video --json
coai-models --mechanism jepa
coai-models --series rl
```

In Python, the catalog exposes the import path, required arguments and supported
tasks before you allocate model weights.

```python
from coai import list_architectures

for family in list_architectures(domain="diffusion_models", modality="text"):
    print(family.package, family.required, family.tasks)
```

See the [🔎 full family map](docs/modeling.md#implementation-map) and
[🧰 checkpoint guide](docs/checkpoint_families.md). Configurations initialize
fresh models. Bring your own inputs, tokenizers and weights. The
[📐 validation guide](docs/packed.md) records which public weights were tested.

## Algorithms

These packages can be used independently of the model registry.

| Area | Algorithms and components | Start here |
| --- | --- | --- |
| [🔭 Attention](src/coai/nn/attention) | Causal and bidirectional masks, GQA, MLA, KDA, sparse routing, recurrent and loop attention | [🧭 Visibility and decoding](docs/research_updates.md) |
| [🧠 Neural layers](src/coai/nn) | RoPE, YaRN, gated feed-forward layers, sparse experts and memory | [🔬 Mechanisms](docs/mechanisms.md) |
| [🔗 Representation learning](src/coai/components) | Contrastive learning, predictive objectives, point clouds and vision-language heads | [🎬 JEPA training](docs/gpt_jepa.md) |
| [🎯 Reinforcement learning](src/coai/rl) | DQN, SAC, TD3, PPO, GRPO, preference losses and on-policy distillation | [📈 Policy objectives](docs/policy.md) |
| [🛠️ Optimization](src/coai/optim) | AdamW, Adafactor, Lion, Muon and Shampoo | [🏋️ Training](docs/training.md) |
| [🎛️ Adaptation](src/coai/tuning) | LoRA, DoRA, quantization and calibration | [🧰 Tuning](docs/tuning.md) |
| [⚡ Inference](src/coai/inference) | KV caching, paged decoding, prefix sharing and generation | [🌊 Streaming](docs/streaming.md) |
| [⚙️ CUDA kernels](src/coai/kernels) | Attention, LayerNorm, rotary embeddings and packed MXFP4 experts | [🧮 Hardware and precision](docs/accelerated.md) |
| [🖧 Distributed training](src/coai/distributed) | Tensor, pipeline, context and optimizer-state partitioning | [🗺️ Systems](docs/systems.md) |
| [🧪 Evaluation](src/coai/harness) | Likelihood, generation, regression reports, SGLang and agent tool traces | [📋 Harness](docs/harness.md) |

## Tracking and contributing updates

Use `coai-models --series jepa --json` to follow a research series across
directories. Each record links a source to a local model, a reusable mechanism
or a hosted API. Hosted entries need a client and service access.

To add a family, follow the [🗂️ source layout](docs/architecture.md#adding-a-family).
Keep the configuration and implementation together, cite the original work
in the code, and add a runnable example and a numerical test. The domain
catalog follows the registered configuration's package automatically.

```sh
python -m pip install -e ".[test]"
python tools/expand_models.py --check
python tools/update_model_index.py --check
python -m pytest -q
```

[📦 Build and verify a wheel](docs/release.md) · [🧪 Regression tests](tests) · [📜 MIT License](LICENSE)
