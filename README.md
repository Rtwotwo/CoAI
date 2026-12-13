<h1 align="center">
  <img src="docs/assets/coai-wordmark.svg" width="420" alt="CoAI">
</h1>

<p align="center">
  <strong>Build a transformer. Change one mechanism. Measure what changed.</strong>
</p>

<p align="center">
  A PyTorch library for language model architecture, efficient inference and post-training.<br>
  Load local checkpoints, inspect each layer and compare training or decoding against a reproducible baseline.
</p>

<p align="center">
  <img alt="CoAI Core 0.14.0" src="https://img.shields.io/badge/CoAI_Core-0.14.0-244C66?style=flat-square">
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.2 or newer" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="MIT license" src="https://img.shields.io/badge/License-MIT-23856D?style=flat-square">
</p>

<p align="center">
  <a href="#installation">📦 Installation</a> &nbsp;·&nbsp;
  <a href="#quickstart">⚡ Quickstart</a> &nbsp;·&nbsp;
  <a href="#model-families">🧩 Models</a> &nbsp;·&nbsp;
  <a href="docs/lineages.md">🧬 Lineages</a> &nbsp;·&nbsp;
  <a href="docs/accelerated.md">⚙️ CUDA &amp; training</a> &nbsp;·&nbsp;
  <a href="docs/packed.md">🧮 MXFP4</a> &nbsp;·&nbsp;
  <a href="docs/modeling.md">🔎 Model internals</a> &nbsp;·&nbsp;
  <a href="docs/checkpoint_families.md">🧰 Checkpoints</a> &nbsp;·&nbsp;
  <a href="docs/mechanisms.md">🔬 Algorithms</a> &nbsp;·&nbsp;
  <a href="docs/frontier.md">🌌 Sparse models</a> &nbsp;·&nbsp;
  <a href="src/coai/nn/attention/README.md">🔬 Attention families</a> &nbsp;·&nbsp;
  <a href="docs/policy.md">🎯 RL</a> &nbsp;·&nbsp;
  <a href="docs/harness.md">🧪 Harness</a> &nbsp;·&nbsp;
  <a href="examples">💻 Examples</a> &nbsp;·&nbsp;
  <a href="docs/quickstart.zh-CN.md">🇨🇳 中文入门</a>
</p>

---

**CoAI** is for experiments where the implementation matters as much as the result.
What does a windowed layer actually keep in its cache? Does a recurrent mixer
produce the same state when a sequence is split into chunks? Can two requests
share a prefix without sharing their next token?

Start with a small model on CPU. Choose the token mixer independently for each
layer, inspect the corresponding PyTorch operation, then compare full-sequence
and incremental outputs on identical inputs. The examples use synthetic data.
No account, pretrained checkpoint or dataset download is required.

## Installation

From the repository root, install the Python distribution `coai-core`. The
import name is `coai`.

```sh
python -m pip install -e .
python -m coai.harness
```

The second command evaluates a seeded, randomly initialized decoder. Its JSON
report is a smoke check, **not** a model-quality benchmark. GPU kernels and
multi-process examples have separate requirements.

For an ordinary local installation, run `python -m pip install .`. See the
[📦 distribution guide](docs/release.md) to build and verify a wheel from source.

## Quickstart

Build a four-layer decoder with a local window, gated memory, latent attention
and a dense final layer. Change `patterns` to run another architecture without
rewriting the training loop.

```python
import torch
from coai import AutoModelForCausalLM, CoAIConfig

torch.manual_seed(7)
config = CoAIConfig(
    vocab_size=256, dim=64, hidden_dim=128, layers=4,
    heads=4, kv_heads=2, window=16, latent_rank=32,
    patterns=("window", "kda", "mla", "dense"),
)
model = AutoModelForCausalLM.from_config(config)
tokens = torch.randint(config.vocab_size, (2, 32))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss = model.loss(tokens)
loss.backward()
optimizer.step()

model.eval()
print(model.generate(tokens[:, :8], max_new_tokens=4).shape)  # torch.Size([2, 12])
```

Inputs are integer IDs of shape `[batch, time]`. Supply **unshifted** labels;
use `-100` for ignored targets. Training accepts right padding. Generation
expects unpadded prompts and returns prompt plus generated IDs.

### Save and reload

```python
model.save_pretrained("runs/tiny-coai")
restored = AutoModelForCausalLM.from_pretrained("runs/tiny-coai")
torch.testing.assert_close(restored(tokens), model(tokens))
```

The local directory contains `config.json` and `model.pt`. Use the same task
factory for saving and loading. The API follows the configuration, backbone
and task-head separation of [🤗 Transformers](https://github.com/huggingface/transformers).
CoAI also reads and writes single-file and sharded SafeTensors for nine
decoder families. See the [🧰 compatibility guide](docs/checkpoint_families.md)
for supported configurations and the [🧪 upstream comparisons](tests/reference).

## Follow a research series

Use the [🧬 algorithm index](docs/lineages.md) to compare 107 milestones
across JEPA, GPT, attention, reinforcement learning, diffusion, optimization
and kernels. Each entry links to a public reference and an importable symbol.
The index identifies hosted GPT endpoints separately from trainable local models.

```sh
python examples/model_lineages.py
python examples/research_updates.py
coai-models --series attention --json
```

See [🧭 visibility rules, JEPA, diffusion and policy updates](docs/research_updates.md)
for the input formats and training boundaries. The [🔎 GPT and JEPA guide](docs/gpt_jepa.md)
covers joint GPT fine-tuning, original checkpoint layouts and eight JEPA training paths.
The [🧪 checkpoint and kernel guide](docs/packed.md) includes a packed GPT-OSS
decoder, CUDA LayerNorm, reference-ViT training and reproducible weight checks.

## Model families

Discover **35 registered model families** without initializing weights.
Filter by task, modality, mechanism or checkpoint format. The
[🔎 implementation guide](docs/modeling.md) maps every family to its
executable model file and explains how to run twelve families in isolation.

```sh
python -m coai.models --json
coai-models --task causal_lm --checkpoint-format safetensors
coai-models --checkpoint-format native_safetensors
coai-models --mechanism ssd
coai-models --series jepa
coai-models --series gpt --json
```

### Weights tested with Transformers 4.57.3

| Architecture | Core mechanisms | Source |
| --- | --- | --- |
| GPT-2 | Conv1D projections, learned positions, causal and cross-attention | [✍️ GPT-2](src/coai/models/gpt2/modeling_gpt2.py) |
| DeepSeek-V3 | MLA, YaRN, group-limited routing and shared experts | [🐋 DeepSeek-V3](src/coai/models/deepseek_v3) |
| Gemma and Gemma 2 | Scaled embeddings, gated GELU, alternating windows and soft-capped logits | [💠 Gemma](src/coai/models/gemma) · [💎 Gemma 2](src/coai/models/gemma2) |
| Llama | GQA, gated MLP and Llama 3 rotary scaling | [🦙 Llama](src/coai/models/llama) |
| Mistral and Mixtral | Local attention, sparse experts and router balancing | [🌬️ Mistral](src/coai/models/mistral) · [🧭 Mixtral](src/coai/models/mixtral) |
| Qwen2 and dense Qwen3 | Mixed windows, projection biases and per-head QK normalization | [🌐 Qwen2](src/coai/models/qwen2) · [💠 Qwen3](src/coai/models/qwen3) |

```sh
python -m pip install -e ".[weights]"
python examples/checkpoint_families.py --family deepseek_v3
```

The example uses a tiny model with random weights. The reference suite checks
the configured text architectures in both directions on CPU. Full-size public
checkpoints, quantized variants and tokenizers are outside that test scope.

### CoAI research models and reusable components

| What you need | Public interface | Implementation |
| --- | --- | --- |
| Select a local architecture | `AutoConfig`, `AutoModel`, `AutoModelForCausalLM` | [🧭 Auto factories](src/coai/models/auto) |
| Compare public GPT designs | `GPT1Config`, `GPT3Config`, `GptOssConfig` | [📜 GPT](src/coai/models/gpt1) · [🪟 GPT-3](src/coai/models/gpt3) · [🧠 gpt-oss](src/coai/models/gpt_oss) |
| Predict audio, video and procedural features | `MJEPAConfig`, `PJEPAConfig` | [🎧 MJEPA](src/coai/models/mjepa) · [🎬 P-JEPA](src/coai/models/pjepa) |
| Mask tokens or generate blocks | `ModernBertConfig`, `BD3LMConfig` | [🧩 ModernBERT](src/coai/models/modernbert) · [🧱 BD3-LM](src/coai/models/bd3lm) |
| Learn pixel and interval flows | `JiTConfig`, `AutoModelForImageGeneration` | [🎨 JiT](src/coai/models/jit) · [🌊 MeanFlow](src/coai/components/diffusion/meanflow.py) |
| Predict representations across views | `LeJEPAConfig`, `VJEPA21Config`, `VLJEPAConfig` | [📷 LeJEPA](src/coai/models/lejepa) · [🎞️ V-JEPA 2.1](src/coai/models/vjepa21) · [🔎 VL-JEPA](src/coai/models/vljepa) |
| Plan across multiple timescales | `HJEPAConfig`, `AutoModelForWorldModeling` | [🧭 H-JEPA](src/coai/models/hjepa) · [🎯 Closed-loop evaluation](src/coai/models/hjepa/evaluation.py) |
| Recurrent SSD or hybrid attention and experts | `Mamba2Config`, `JambaConfig` | [🐍 Mamba-2](src/coai/models/mamba2) · [🧬 Jamba](src/coai/models/jamba) |
| Fill arbitrary token spans | `LLaDAConfig`, `AutoModelForMaskedLM` | [📝 LLaDA](src/coai/models/llada) |
| Train a masked image encoder | `IJepaConfig`, `AutoModelForPreTraining` | [🖼️ I-JEPA](src/coai/models/ijepa) |
| Denoise images and sample flow trajectories | `DiTConfig`, `AutoModelForImageGeneration` | [🎨 DiT](src/coai/models/dit) |
| Predict masked video tubelets | `VJEPAConfig`, `AutoModelForPreTraining` | [📹 V-JEPA](src/coai/models/vjepa) |
| Learn and imagine categorical world states | `DreamerConfig`, `AutoModelForWorldModeling` | [🌙 Dreamer](src/coai/models/dreamer) |
| Hidden states or causal token logits | `CoAIModel`, `CoAIForCausalLM` | [🧠 CoAI decoder](src/coai/models/coai) |
| Span extraction and multiple-choice scoring | `AutoModelForQuestionAnswering`, `AutoModelForMultipleChoice` | [📜 GPT choices](src/coai/models/gpt1) · [✍️ GPT-2](src/coai/models/gpt2) · [📖 BERT](src/coai/models/bert) |
| Joint masked-token and sentence pretraining, sequence and token labels | `BertConfig`, `AutoModelForPreTraining`, `AutoModelForMaskedLM`, `AutoModelForSequenceClassification`, `AutoModelForTokenClassification` | [📖 BERT](src/coai/models/bert) |
| Cached encoder-decoder generation and beam search | `T5Config`, `AutoModelForSeq2SeqLM` | [🔁 T5](src/coai/models/t5) |
| Encode images or masked video frames into a visual prefix | `MoonViTConfig`, `AutoModel` | [🎞️ MoonViT](src/coai/models/moonvit) |
| Bidirectional or source-conditioned states | `Encoder`, `Seq2SeqTransformer` | [🔀 Encoder](src/coai/models/encoder) |
| Predict and verify a block of future tokens | `MultiTokenPredictor` | [⏩ Multi-token heads](src/coai/components/multi_token) |
| Image features and classification | `AutoModelForImageClassification`, `ViTConfig`, `ResNetConfig` | [🖼️ ViT](src/coai/models/vit) · [🧱 ResNet](src/coai/models/resnet) |
| Point-cloud or self-distilled features | `PointEncoder`, `DINOLoss` | [📷 Vision](src/coai/components/vision) |
| Image-text alignment, captioning and offline imitation | `ContrastiveModel`, `VisionLanguageModel`, `ActionPredictor` | [🔗 Multimodal](src/coai/components/multimodal) |
| Noise-conditioned patch generation | `DiffusionTransformer` | [🌫️ Diffusion](src/coai/components/diffusion) |
| Gated recurrent baselines | `RecurrentEncoder` | [🔁 Sequence](src/coai/components/sequence) |

The original `DecoderConfig` and `CausalLM` names remain available.
Standalone backbones take family-specific inputs; only registered configurations
participate in automatic model selection.

## Explore the algorithms

### Mechanism index

| Area | Mechanisms | Guide |
| --- | --- | --- |
| Attention | MHA, MQA, GQA, rotary positions, YaRN, ALiBi, local and routed sparsity, MLA | [🔍 Attention](docs/attention.md) |
| Linear and sparse attention | Kimi Linear and K3 KDA, Qwen Gated DeltaNet, MiniMax Lightning and MSA2, DeepSeek CSA2 | [🔬 Implementation map](src/coai/nn/attention/README.md) |
| Long context | Dilated windows, dyadic prefix summaries, bucketed relative bias, RWKV time mixing | [🌌 Mixer designs](docs/mechanisms.md) |
| Expert routing | Gated shared experts in the decoder and soft slot routing in the encoder | [🧩 Expert modules](src/coai/nn/experts) |
| Sparse models | Overlapping and high compression, shared top-k indices, block retrieval and visual prefixes | [🌌 Design guide](docs/frontier.md) |
| CUDA | GQA, paged and block-sparse reads, RMSNorm, RoPE, gated MLP, cross entropy and AdamW | [⚙️ Device code](src/coai/kernels/cuda) |
| Continuous control | SAC, TD3, TD3+BC, IQL, n-step returns and prioritized replay | [🎮 Control trainers](src/coai/rl/control) |
| Online RL | PPO, Dual-Clip PPO, GRPO, GSPO, Dr. GRPO, DAPO with dynamic sampling, SAPO, CISPO, RLOO, LUSPO, VESPO and V-trace | [🎯 Policy objectives](docs/policy.md) |
| On-policy distillation | OPD, OPSD, vOPD and β-OPSD | [🧑‍🏫 Distillation](src/coai/rl/distillation) |
| Policy research | GDPO, GFPO, GMPO, STAPO, DVPO, three DGPO objectives and diffusion policies | [🧪 Algorithm boundaries](docs/research_updates.md#reinforcement-learning-entry-points) |
| Offline alignment | DPO, IPO, SimPO, ORPO, CPO, hinge, NCA, APO and SPPO | [⚖️ Preference losses](src/coai/rl/preference) |
| Optimization | Eighteen update rules with parameter grouping and restart tests | [🛠️ Optimizers](src/coai/optim) |
| Streaming | GLA, KDA, retention, selective state spaces, multi-stream residuals, n-gram memory | [🌊 Streaming](docs/streaming.md) |
| Training | Grouped MoE, shared experts, AdamW, Lion, Muon, Adafactor, PPO and GRPO | [🏋️ Training](docs/training.md) |
| Adaptation | LoRA, DoRA, weight-only quantization, DPO, IPO and SimPO | [🎛️ Tuning](docs/tuning.md) |
| Systems | Paged KV, parallel layers, distributed optimizer state and numerical comparisons | [⚙️ Systems](docs/systems.md) |
| Evaluation | Cached and full scoring, rolling windows, SGLang, report merging, tool hooks and replay | [🧪 Harness](docs/harness.md) |
| Development | Configuration, model registries, source layout and compatibility | [🗂️ Architecture](docs/architecture.md) |

## Reproduce an experiment

Run these scripts after installing the package. Each entry starts from a small
local model and prints the quantities it measures.

| Question | Runnable example |
| --- | --- |
| Which backbone or task head does a configuration create? | [🧩 auto_models.py](examples/auto_models.py) |
| How do I exchange sharded model weights? | [🧰 checkpoint_families.py](examples/checkpoint_families.py) |
| How do recurrent decoding and masked diffusion differ? | [🔍 architecture_collection.py](examples/architecture_collection.py) |
| How do I train video and latent dynamics models? | [📹 vjepa.py](examples/vjepa.py) · [🌙 dreamer.py](examples/dreamer.py) |
| How do I inspect attention and reuse a prefix across two requests? | [🔍 gpt2_family.py](examples/gpt2_family.py) |
| How do I train GPT-2, BERT and T5 on token IDs? | [📚 text_families.py](examples/text_families.py) |
| How do I train a GPT story classifier and probe a JEPA teacher? | [🎥 gpt_jepa.py](examples/gpt_jepa.py) |
| How do I train LLM-JEPA and evaluate a hierarchical world model? | [🧬 model_lineages.py](examples/model_lineages.py) |
| How do I train a sparse stack and attach video features? | [🎞️ frontier_models.py](examples/frontier_models.py) |
| How do masks, incremental decoding and depth loops differ? | [🔭 attention_paths.py](examples/attention_paths.py) |
| How do I train and check seven attention schedules? | [🔬 attention_families.py](examples/attention_families.py) |
| How can I compare group policy updates and preference losses? | [🎯 policy_objectives.py](examples/policy_objectives.py) |
| Can I reproduce an evaluation from separate partitions? | [🔬 evaluate_shards.py](examples/evaluate_shards.py) |
| Does cached decoding agree with full causal attention? | [📐 compare_attention.py](examples/compare_attention.py) |
| How much state do four different mixers retain after 37 tokens? | [🌠 mixer_families.py](examples/mixer_families.py) |
| How do I clip whole responses or bootstrap truncated trajectories? | [🎲 sequence_policy.py](examples/sequence_policy.py) |
| Which caches grow with the prefix? | [📏 streaming_decoder.py](examples/streaming_decoder.py) |
| Can two requests branch from the same partial KV page? | [📄 paged_decode.py](examples/paged_decode.py) |
| How does load correction affect router utilization? | [⚖️ train_moe.py](examples/train_moe.py) |
| Do two CPU expert shards match an unsharded model? | [🔬 expert_parallel.py](examples/expert_parallel.py) |
| How do tensor, context, pipeline and optimizer partitions compare? | [🖧 distributed_training.py](examples/distributed_training.py) |
| How much error do AWQ, GPTQ and FP8 introduce? | [📊 calibration.py](examples/calibration.py) |
| Can I check fused residual RMSNorm separately? | [🛠️ fused_norm.py](examples/fused_norm.py) |
| How are prompt rewards converted into policy updates? | [🎯 train_policy.py](examples/train_policy.py) |
| How do I train preference adapters on an INT4 base? | [🪶 preference_tuning.py](examples/preference_tuning.py) |
| What happens when a requested tool is not authorized? | [🛡️ agent_harness.py](examples/agent_harness.py) |

## CUDA and training

The [⚙️ runtime guide](docs/accelerated.md) covers device requirements, precision,
measurement scope and gradient support. Run the [🧪 offline example](examples/algorithm_systems.py)
on CPU first. Select CUDA explicitly on an NVIDIA system with CUDA PyTorch and NVRTC.

```sh
python examples/algorithm_systems.py
python examples/algorithm_systems.py --device cuda
coai-bench --device cuda --dtype float16 --length 256 --width 64 --repeats 30 --output kernels.json
```

## Evaluation harness

Use the same tokenized cases and a saved model to establish a baseline. The
second command reports metric differences and returns a failing exit status
if any metric regresses beyond the chosen tolerance.

```sh
coai-eval --model runs/tiny-coai --suite examples/suite.jsonl --output baseline.json
coai-eval --model runs/tiny-coai --suite examples/suite.jsonl --baseline baseline.json
```

Use `coai-eval --backend checked` to compare every cached score and generated
token with a full forward pass before producing aggregate metrics.

See [🧾 the case format](docs/harness.md) before evaluating your own data.
The separate Agent Harness accepts explicitly registered Python callbacks.
Its budgets limit the interaction loop; they do not sandbox untrusted code.

## Run the regression suite

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python examples/compare_attention.py
```

The [🧪 tests](tests) compare sparse outputs and gradients with independent
references, check cache branches and checkpoint round trips, and exercise
policy losses on hand-computed trajectories. The comparison script also
runs each of the 31 decoder patterns and one mixed stack.

The [✨ animated wordmark](docs/assets/coai-wordmark.svg) respects reduced
motion preferences. A [🖼️ static PNG](docs/assets/coai-wordmark.png) is
available for readers without SVG support.

## Scope and license

These are readable research implementations, not production serving kernels.
Logical cache bytes are not peak GPU memory. Numerical parity on CPU is not a
GPU throughput result. Use the hardware-specific comparisons before drawing
performance conclusions.

Distributed under the [📜 MIT License](LICENSE).

