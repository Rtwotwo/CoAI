# CoAI — Co-create AI. Connect Tasks.

**“Co” means together.** CoAI is an open-source PyTorch library for
people who want to learn and build AI together. Start with a model,
change one layer, train it and compare the results. Share a reproducible
experiment or [🤝 contribute an implementation](https://github.com/Rtwotwo/CoAI/blob/main/.github/CONTRIBUTING.md).

Our goal is to connect AI capabilities across tasks. For example, a system
could read a diagram, check it against a document and explain the differences.
Today you can explore multimodal models, generation, tool use and evaluation
through the same package, or reuse individual components in your own projects.

Try the [📦 offline parcel sorter](https://github.com/Rtwotwo/CoAI/blob/main/examples/connected_tasks.py).
It trains a tiny vision-language model on CPU, asks two questions about one
image and combines both answers with a routing rule you can change.

[🗺️ Models](https://github.com/Rtwotwo/CoAI/blob/main/docs/modeling.md#implementation-map) · [🧬 Research index](https://github.com/Rtwotwo/CoAI/blob/main/docs/lineages.md) · [🧪 Examples](https://github.com/Rtwotwo/CoAI/blob/main/examples/README.md) · [🇨🇳 中文指南](https://github.com/Rtwotwo/CoAI/blob/main/docs/quickstart.zh-CN.md)

## Installation

The distribution is `coai-core`. Import it as `coai`. It requires Python 3.10+
and PyTorch 2.2+. From a checkout, run `python -m pip install .`. To install
a local wheel, pass its path to `python -m pip install`.

The wheel includes the training planner, evaluation commands and CUDA
sources. These commands run offline on CPU after installation.

```sh
coai-train verify-llama4
coai-train plan --model llama4-scout-17b-16e
coai-bench long-context --family llama4_text --lengths 7 8 9 --chunk-size 8
coai-bench prefill --family llama4 --repeats 1
coai-bench continuous --family llama4 --repeats 1
coai-bench paged-continuous --family llama4 --repeats 1
coai-bench shared-pages --family llama4 --repeats 1
coai-bench shared-prefill --family llama4 --repeats 1
coai-bench paged-suffix --family llama4 --repeats 1
coai-bench packed-suffix --family llama4 --repeats 1
coai-bench vision-suffix --family llama4 --repeats 1
coai-bench host-planning --family llama4 --repeats 1
coai-bench prepared-images --family llama4 --repeats 1
coai-bench image-spans --family qwen3_vl --repeats 1
coai-bench image-planning --family mistral3 --repeats 1
coai-bench vision-budget --family mistral3 --repeats 1
coai-bench anyres-budget --max-tiles 2 --repeats 1
coai-bench anyres-queries --query-chunk-size 32 --repeats 1
coai-bench llava-batches --family llava_next_video --repeats 1
coai-bench llava-repack --family llava_next_video --repeats 1
coai-bench qwen-batches --family qwen3_vl --repeats 1
coai-bench prefix-pressure --family llava_next_video --budget-percent 150 --repeats 1
coai-bench hybrid-pressure --family qwen3_5 --length 16 --repeats 1
coai-bench hybrid-pressure --edit-burst --max-replay-tokens 16 --checkpoint-policies bounded budgeted
coai-bench hybrid-sharing --length 64 --answers 4 --repeats 1
coai-bench split-decode --device cpu --lengths 128 512
```

Use the [Llama 4 guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/llama4.md)
for image prompt packing and the [CUDA benchmark](https://github.com/Rtwotwo/CoAI/blob/main/docs/split_decode.md)
for backend requirements.
For ragged batches, [bound each encoder call](https://github.com/Rtwotwo/CoAI/blob/main/docs/vision_budget.md)
and measure the trade-off between CUDA peak memory and time to first token.
For repeated images, [register a CPU snapshot](https://github.com/Rtwotwo/CoAI/blob/main/docs/prepared_images.md)
and compare submission cost including the first preparation.

## Discover models and algorithms

Use `coai.models.lm` for language and sequence models and `coai.models.vlm`
for image-only and image-text models. `coai.models.jepa` contains predictive
encoders and the Dreamer comparison. `alm` and `vg` cover audio and video
generation. Standalone attention is in `coai.nn.attn`. Low-level device
operators are in `coai.ops`. For example, `coai-bench image-sharing`
runs the visual KV comparison in `coai.harness.vlm`.

```sh
coai-models --list-domains
coai-models --domain vlm --task image_classification
coai-models --task image_text_to_text
coai-models --family loop
coai-models --task audio_text_to_audio
coai-bench multimodal --choices 4
coai-bench cross --tokens 64
coai-bench image-reuse --tokens 8 --warmup 0 --repeats 1
coai-bench image-snapshots --tokens 8 --warmup 0 --repeats 1
coai-bench long-context --family qwen3_moe --lengths 63 64 65
coai-models --modality video --json
coai-models --domain jepa
coai-models --series generation
coai-models --family jepa
coai-models --family gpt
coai-models --family chinese_llm
coai-models --mechanism jepa --task world_modeling
coai-attention --group linear
coai-attention --group sparse --json
coai-models --series rl
```

The catalog covers language, sequence modeling, computer vision, multimodal
learning, self-supervised learning, diffusion and world models. The research
index also lists reusable algorithms and optional hosted APIs.

The JEPA collection includes image, video, language and action-conditioned
models such as LeWM, LeWAM and H-JEPA, plus the Dreamer comparison baseline.
The `coai.models.jepa` directory also contains the training harness, probes and checkpoint tools.
Local GPT models cover GPT-1, GPT-2, GPT-3 and GPT-oss. The Chinese language
model collection includes Qwen2, Qwen3, [Qwen3 MoE](qwen3_moe.md), [Qwen3-VL](vision_language.md), Qwen3.5 dense and MoE text, DeepSeek-V3, GLM-4-0414 and Kimi K2.
[Gemma 3](gemma3.md) accepts text or interleaved images and text. Use
`coai-bench prefix --family gemma3` to compare full prefill, repeated
requests and a changed instruction. The [precision harness](attention_precision.md)
checks reduced-precision shared attention on LoopVL.

[HRM-Text and LoopVL](recurrent_depth.md) share parameters across repeated
Transformer calls while retaining separate KV histories. Try
`coai-bench recurrent` to measure the cost of increasing depth.
[Qwen3-VL](qwen3_media_cache.md) reuses visual projections across timestamp
edits. [Prefix profiling](prefix_profile.md) compares packed and separate KV
allocations. [SDPO](sdpo.md) handles text feedback and multimodal response
alignment. [V-JEPA 2-AC](vjepa2_ac.md) learns dynamics from frozen patches.
[Music-JEPA](music_jepa.md) aligns spectrograms with key and pedal controls.
[Entropy-aware distillation](advanced_opd.md) and [TAPO](advanced_policy.md)
both train from sampled responses.

[Llama 3.2 Vision](mllama.md) exposes reusable image memory and a prompt KV budget.
Use [per-image reuse](mllama_image_reuse.md) to change the image groups between questions.
[Register CPU snapshots](mllama_image_reuse.md#register-images-once) to keep processed tiles across KV evictions.
The [long-context harness](long_context.md) compares per-token scores and decoder state.
Use `from coai import build_attention, list_attention` for standalone layers.

## Measure output-layer training costs

Use `coai-bench loss` to compare dense and tiled FP32 projection losses
against an independent CPU loss and gradient calculation. On a CUDA device,
`coai-bench loss --device cuda --budget-mib 72` ranks verified options by
median training time within an extra allocation budget.

Run `coai-bench distill` for a small offline student and teacher comparison.
[🎓 On-policy distillation](https://github.com/Rtwotwo/CoAI/blob/main/docs/distillation.md)
supports tiled vocabulary projections with `OPDConfig(vocab_chunk_size=4096)`.

Run `coai-bench sigreg` to compare [🧩 JEPA regularization](https://github.com/Rtwotwo/CoAI/blob/main/docs/sigreg.md)
and feature gradients against a CPU complex128 reference. LeJEPA, LeWM,
LeWAM and H-JEPA support recomputation and an optional NVIDIA CUDA backend.

Run `coai-bench denoise` to check [🎭 masked diffusion training](https://github.com/Rtwotwo/CoAI/blob/main/docs/masked_diffusion.md).
LLaDA and BD3-LM can project only corrupted positions and stream the output vocabulary
with `coai.losses.MaskedDiffusionLoss`.

Run `coai-bench mla` to compare [🗜️ DeepSeek-V3 and Kimi K2 caches](https://github.com/Rtwotwo/CoAI/blob/main/docs/mla_cache.md)
against an expanded FP32 reference. Start with a tiny CPU layer or select a
full-width attention module on CUDA. Add `--device cuda --include-cuda` for
the [⚙️ native online MLA read](https://github.com/Rtwotwo/CoAI/blob/main/docs/mla_cuda.md)
with first-order gradients.

Use `coai-bench muon` to compare [🧮 Gram Newton-Schulz](https://github.com/Rtwotwo/CoAI/blob/main/docs/gram_muon.md)
and the standard matrix update. Both Muon and NorMuon support the opt-in
`ns_backend="gram"` setting.

## Continue a shared visual prompt

Use `AutoModelForImageTextToText` with `idefics3`, `gemma3`, `qwen3_vl`
or `loopvl`. [Resumable branches](https://github.com/Rtwotwo/CoAI/blob/main/docs/branches.md)
keep a single copy of the prompt until a caller requests an independent
cache. Run `coai-bench branches` for paired measurements. The optional
`vision` extra enables raw RGB splitting in `Idefics3Processor`.

## Run a vision model

```python
import torch
from coai import AutoModelForImageClassification, ViTConfig

config = ViTConfig(image_size=32, patch_size=8, num_labels=10,
                   dim=64, heads=4, layers=2, hidden_dim=128)
model = AutoModelForImageClassification.from_config(config)
assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
```

## Reuse a policy estimator

```python
import torch
from coai.rl import relative_advantages

rewards = torch.tensor([[1., 2., 3.], [4., 4., 4.]])
print(relative_advantages(rewards, baseline="leave_one_out"))
```

## Weights and evaluation

Models start with randomly initialized weights. Users supply inputs, tokenizers
and any pretrained parameters. The
[🧰 checkpoint guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/checkpoint_families.md)
documents supported layouts and optional dependencies.

Run `coai-eval` to score tokenized cases and `coai-bench` to compare kernels.
See the [⚙️ device and training guide](https://github.com/Rtwotwo/CoAI/blob/main/docs/accelerated.md)
for CUDA requirements, precision and timing methodology.
