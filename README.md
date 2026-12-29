<h1 align="center">
  <img src="docs/assets/coai-wordmark.svg" width="420" alt="CoAI">
</h1>

<p align="center">
  <strong>Co-create AI. Connect Tasks.</strong><br>
  开发者共创，AI 跨任务协同。
</p>

<p align="center">
  <img alt="CoAI Core 0.16.0" src="https://img.shields.io/badge/CoAI_Core-0.16.0-244C66?style=flat-square">
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.2 or newer" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="MIT license" src="https://img.shields.io/badge/License-MIT-23856D?style=flat-square">
</p>

<p align="center">
  <a href="#installation">📦 Install</a> &nbsp;·&nbsp;
  <a href="#quickstart">⚡ Quickstart</a> &nbsp;·&nbsp;
  <a href=".github/CONTRIBUTING.md">🤝 Contribute</a> &nbsp;·&nbsp;
  <a href="docs/live.md">🎙️ Live decoding</a> &nbsp;·&nbsp;
  <a href="docs/recipes.md">🏋️ Training recipes</a> &nbsp;·&nbsp;
  <a href="docs/wan.md">🎞️ Video generation</a> &nbsp;·&nbsp;
  <a href="#choose-a-loss-under-a-memory-budget">📏 Loss benchmark</a> &nbsp;·&nbsp;
  <a href="#model-families">🗂️ Model families</a> &nbsp;·&nbsp;
  <a href="#jepa-and-world-models">🧩 JEPA</a> &nbsp;·&nbsp;
  <a href="#gpt-and-other-language-models">💬 LLMs</a> &nbsp;·&nbsp;
  <a href="docs/vision_language.md">📷 Vision-language KV</a> &nbsp;·&nbsp;
  <a href="#attention">🔭 Attention</a> &nbsp;·&nbsp;
  <a href="#algorithms">🔬 Algorithms</a> &nbsp;·&nbsp;
  <a href="examples/README.md">🧪 Examples</a> &nbsp;·&nbsp;
  <a href="docs/quickstart.zh-CN.md">🇨🇳 中文指南</a>
</p>

---

**The “Co” in CoAI means together.** We bring developers together to build AI
and connect AI capabilities to solve problems that span multiple tasks.

**Co-create AI.** CoAI is an open-source PyTorch library where people learn
from one another by building models, algorithms and tools together.
Follow a [📄 paper](docs/lineages.md) into its [🔍 implementation](docs/modeling.md#implementation-map),
run an experiment or [🤝 contribute](.github/CONTRIBUTING.md) a test someone else can build on.

**Connect tasks.** Our goal is to make AI capabilities work together on
one problem. Imagine an assistant that reads a diagram, checks its claims
against a document and revises its explanation when you point to a new detail.
You can already experiment with [📷 multimodal inputs](docs/vision_language.md),
[🛠️ tool use](docs/agentic_generation.md) and [🎙️ live corrections](docs/live.md).

**Try it on CPU.** In the [📦 parcel sorter](examples/connected_tasks.py),
a tiny model answers two questions about one image. What color is the parcel?
Which belt is it on? A rule turns both answers into one instruction.
Change the routing rule without retraining the model.

**Can a model change its answer mid-sentence?** The [🎙️ Skydive harness](docs/skydive.md)
accepts new frames, text and speech transcripts while a local decoder is
working. Try a correction with two small models on CPU. No downloads are
needed after installation.

```sh
git clone https://github.com/Rtwotwo/CoAI.git
cd CoAI
python -m pip install -e .
python examples/connected_tasks.py
coai-bench live --family internvl --family mistral3 --tokens 4 --repeats 1
```

With the released SmolVLM-256M weights, a correction and four solid-color
frames produced four complete answers. All 24 output tokens matched separate
Transformers runs. On a different test with seven tiny models, a shared KV
cache preserved all 182 tokens and reduced the median runtime for three models.

[🎙️ Replay the interruption](docs/live.md) · [📊 Inspect the checkpoint trace](docs/benchmarks/smolvlm-256m-live.json) · [🔍 Check BF16 decisions](docs/precision_results.md)

Want to inspect video prompts layer by layer? Run `python examples/hybrid_multimodal.py`
or use the Qwen3.5 notebook.

[📓 Open the notebook](notebooks/hybrid_cache_replay.ipynb) · [🪄 Run in Colab](https://colab.research.google.com/github/Rtwotwo/CoAI/blob/main/notebooks/hybrid_cache_replay.ipynb) · [🧪 Reproduce a result](.github/CONTRIBUTING.md)

The [🎬 replay](docs/hybrid_multimodal.md) pauses one branch and checks each
layer against recomputation. Try [🔁 reuse across requests](docs/hybrid_prefix.md),
[📊 compare four cache policies](docs/hybrid_cache.md) or
[🧠 train a Qwen3.5 MoE draft head](examples/qwen3_5_moe_vl.py).

| What you can check | Reproduction |
| --- | --- |
| A Qwen3.5-0.8B token changed even with cross-request caching off. Two candidates tied at stored precision. All 22 paths agreed in FP32 on this image pair | [🔍 Reproduce the tie](notebooks/README.md#can-a-cache-miss-change-the-next-token) |
| All 48 next-token choices matched Transformers 5.5.4 on three short FP32 fixtures with the released Qwen3.5-0.8B weights | [🔬 Full checkpoint and error bounds](docs/qwen3_5_vl.md) |
| Grouping 16 padded requests cut one small Gated DeltaNet layer's median forward time from 122.09 to 30.84 ms on an RTX 3060 Laptop GPU. Peak extra allocation rose from 0.58 to 1.21 MiB | [⏱️ Workload, training results and samples](docs/recurrent_batch.md) |

Explore the wider collection of **AI algorithms by field** through the
[🗺️ model index](docs/modeling.md#implementation-map),
[🧬 papers and implementations](docs/lineages.md) or
[🧪 runnable examples](examples/README.md). It includes language and vision
models, JEPA, speech, diffusion, RL objectives, attention layers and optimizers.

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

### Choose a model size

Use one training loop across [39 published model configurations](docs/recipes.md) and
17 small fixtures. Inspect Llama 3.1 at 405B parameters on the meta device
without allocating its weights. Run a two-update training example on CPU.

```sh
coai-train list --family llama
coai-train verify-llama4
coai-train plan --model llama4-maverick-17b-128e
coai-train plan --model llama-3.1-405b
coai-train plan --recipe examples/recipes/qwen35_397b_plan.json --world-size 8
python examples/recipe_moe_video.py
coai-train run --recipe examples/recipes/llama_debug.json --data examples/recipes/tokens.jsonl --checkpoint llama-debug.pt
```

[📐 Size catalog](src/coai/training/scales) · [🧠 Train and resume](docs/recipes.md) · [🖼️ Tune the visual connector](examples/recipe_smolvlm.py)

Train [Llama 4 Scout and Maverick](docs/llama4.md), [LLaVA 1.5](docs/llava.md), [LLaVA-NeXT](docs/llava_next.md),
[LLaVA-NeXT-Video](docs/llava_next_video.md),
[SmolVLM2](docs/smolvlm_video.md) or
[Qwen3.5 MoE](docs/recipes.md#train-two-text-horizons) on visual prompts
with text-only answers. Check [patch positions](docs/patch_positions.md)
and [sliding video windows](docs/video_prefix.md) against full recomputation.
The [🎞️ video replay](docs/video_groups.md) measures when an edited clip can reuse
individual frames. On an 11-request LLaVA-NeXT-Video trace, CLIP processed
11 frames with group reuse and 55 with whole-clip reuse. The report also
shows the extra recurrent memory that finer boundaries can cost.

[🎞️ Train on local media](docs/visual_data.md) · [🔬 Compare KV storage layouts](docs/video_storage.md)

[🔗 Train the connector](docs/connector_training.md) · [🖼️ Replay an image edit](docs/anyres.md) · [📏 Check image positions](docs/visual_context.md)

Inspect [Ministral 3](docs/ministral3.md) at 3B, 8B or 14B and train a
small visual connector. The harness can place the second image across a
YaRN boundary and compare every layer with a fresh forward pass.

```sh
coai-train plan --model ministral-3-14b
coai-train plan --recipe examples/recipes/llava_next_connector.json
coai-bench vision-context --family ministral3_vl --boundaries 127 128 129
coai-bench anyres
coai-bench video-groups --family llava_next_video
coai-bench session-pressure --family llava_next_video
coai-bench image-edits --repeats 1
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
coai-bench prefix-streams --family llama4 --repeats 1
coai-bench expert-decode --device cpu --tokens 1 8 9 --repeats 1
coai-bench split-decode --device cpu --lengths 512 2048
```

[📊 Split decoding](docs/split_decode.md) compares contiguous and paged CUDA
attention against a single pass. [🧭 Session pressure](docs/session_pressure.md)
checks whether an interrupted video stream displaces another user's KV.
[🖼️ Llama 4 image edits](docs/image_edits.md) checks each visible KV plane,
cancels stale output and compares private and shared caches at equal capacity.
[📥 Variable-length prefill](docs/prefill.md) schedules image and text
requests under one KV limit across ten model families. Inspect per-request
waiting time and compare padded, cold and cached execution.

[🔄 Continuous image-to-text batching](docs/continuous.md) accepts new
requests between tokens, releases cancelled slots and replays prompts
within a namespace. Compare total time, first-token latency and token
gaps on [📊 ten measured GPU traces](docs/benchmarks/continuous-3060.json).

[🧩 Paged CUDA decoding](docs/paged_continuous.md) reads different image
and text histories in one step without rebuilding a dense cache. Inspect
[📈 per-request samples](docs/benchmarks/paged-continuous-3060.json)
or run the [🔎 offline catalog check](tools/verify_catalog.py) against
an installed wheel before allocating a large model.

[🗂️ Shared prompt pages](docs/shared_pages.md) let concurrent readers reuse
the same image and question while keeping generated tokens private.
Inspect [📊 the paired GPU traces](docs/benchmarks/shared-pages-3060.json)
for active KV, first-step time and token agreement at a fixed pool size.

[🧭 CPU prompt planning](docs/host_planning.md) validates owned images
before GPU admission. Try [🧪 the Mistral 3 example](examples/host_planning.py)
or compare [📊 submit and execution transfers](docs/benchmarks/smolvlm-planning-3060.json).

**Asking several questions about one image?** [🖼️ Register it once](docs/prepared_images.md)
and use its handle alongside raw images or token IDs. The
[🧪 LLaVA example](examples/prepared_images.py) checks every prediction.
The [📊 SmolVLM replay](docs/benchmarks/smolvlm-prepared-3060.json)
counts initial processing time and checks all 41 next-token distributions.

When the same images move between questions, [🧩 reuse their validated spans](docs/image_spans.md).
Run the [🧪 Qwen3-VL example](examples/image_spans.py) to see which text
pages and image projections survive after swapping two images.

For prompts with mixed aspect ratios, [🖼️ plan from registered images](docs/image_planning.md)
without padding them to a common canvas at submission. The
[🧪 Mistral 3 example](examples/image_planning.py) fits both image orders
into a 2 KiB waiting queue, with registered images budgeted separately.

[🧮 Bound each vision call](docs/vision_budget.md) by input bytes and patches.
The [🧪 four-image example](examples/vision_budget.py) groups similar shapes
while preserving the prompt order. Run `coai-bench vision-budget` to compare
first-token latency, CUDA peak allocation and warm projection reuse.

For LLaVA-NeXT, [🧩 split one large image across CLIP calls](docs/anyres_budget.md)
and [🧪 reuse unchanged crops after an edit](examples/anyres_budget.py).
The guide reports vision-only and end-to-end memory separately.

[🔎 Compare text attention after an image edit](docs/anyres_queries.md) with
`coai-bench anyres-queries`. The [🧪 two-image example](examples/anyres_queries.py)
checks every KV layer against a fresh forward pass.

[🧩 Keep unequal LLaVA prompts live](docs/llava_batches.md) under one KV
budget. [🎬 Fork a video request](examples/llava_batches.py), pause a
text row and replay an edited frame. Run `coai-bench llava-batches` to
compare single requests, length buckets and padding on the same inputs.
[📦 Check overlapping KV](docs/llava_repack.md) before dropping requests
or forking answer candidates. `coai-bench llava-repack` measures the
extra allocation while both snapshots exist.

[🎞️ Retain Qwen video prompts](docs/qwen_batches.md) and
[🌿 fork two text answers](examples/qwen_batches.py) without replaying
the vision encoder. Run `coai-bench qwen-batches` to see which keys and
image features survive an edited frame or a changed timestamp.

[🧮 Compare four KV eviction policies](docs/prefix_pressure.md) with
`coai-bench prefix-pressure`. Watch three users compete for one video
cache, then [🌿 resume an evicted answer](examples/prefix_pressure.py)
from its private snapshot.

[🧠 Size Qwen3.5 hybrid state](docs/hybrid_pressure.md) for dense and
MoE decoders before loading weights. [🎞️ Fork a retimed video](examples/hybrid_pressure.py)
after clearing the shared store. Run `coai-bench hybrid-pressure` to
compare checkpoint placements, replayed tokens and synchronized times.

[⏱️ Limit replay after edits](docs/bounded_replay.md) in long video prompts.
[🧮 Try a fixed cache budget](examples/bounded_replay.py) and check whether
a short text request still leaves room for the video answer.

[🎞️ Share attention pages across video answers](docs/hybrid_sharing.md)
and [📐 compare private and shared KV](examples/hybrid_sharing.py).
Run `coai-bench hybrid-sharing` to distinguish the memory saved at
equal work from the speed gained or lost under eviction pressure.

[🖼️ Share image projections](docs/vision_suffix.md) across questions even
when their language prefixes differ. Compare [🧪 two waves of edits](examples/vision_suffix.py)
and [📊 released SmolVLM results](docs/benchmarks/smolvlm-vision-3060.json)
before setting a vision memory budget.

[⚡ Packed image edits](docs/packed_suffix.md) run unequal question tails
in one decoder call. The [🧪 example](examples/packed_suffix.py) covers
image changes and cancellation. [📊 SmolVLM-256M measurements](docs/benchmarks/smolvlm-edits-3060.json)
show the trade-off between latency and temporary memory.

[📖 Direct prefix reads](docs/paged_suffix.md) let ten image-to-text
families edit questions or add images without copying the matched KV
into a contiguous cache. Run the [🧪 example](examples/paged_suffix.py)
or inspect the [📊 paired GPU traces](docs/benchmarks/paged-suffix-3060.json).

[🖼️ Batched shared prefill](docs/shared_prefill.md) encodes unrelated
images together while duplicates borrow full pages. The
[📊 mixed request traces](docs/benchmarks/shared-prefill-3060.json)
include padding, interruption, late replay and per-token scores.

[🔀 Read-only KV scoring](docs/prefix_streams.md) compares forked, serial
and multi-stream answers. [⚙️ Expert decoding](docs/expert_decode.md)
checks native dispatch and measures a full Llama 4 MoE layer.

One JSONL file can interleave images, frame sequences and token IDs. The
recipe selects the processor, supervises answer tokens and verifies the
dataset when resuming. Try the [two-step example](examples/recipe_visual_data.py)
with the `weights` extra installed.

### Choose a loss under a memory budget

Run `coai-bench loss` on CPU to check the forward pass and both gradients.
On CUDA, set a budget for extra allocations during the output layer's training step.

```sh
coai-bench loss --device cuda --tokens 2048 --width 256 --vocab 32768 --budget-mib 72
```

On one RTX 3060 Laptop GPU, the fastest verified setting within 72 MiB used
**66.10 MiB and 52.51 ms**. Dense PyTorch used **768.00 MiB and 29.65 ms**.
These measurements cover the FP32 projection, cross entropy and backward pass.
See the [📏 raw report](docs/benchmarks/linear-loss-3060.json) and
[🧩 training example](docs/hybrid_text.md) to reproduce the trade-off or use
`coai.linear_cross_entropy` with an existing PyTorch model.

For a bias-free language head, [⚙️ CUDA linear cross entropy](docs/linear_ce.md)
uses one reusable score tile in the forward and backward passes. An RTX 3060
Laptop GPU run with 2,048 tokens and 32,768 classes used 50.04 MiB of extra
memory at a 1,024 × 4,096 tile size. Dense PyTorch used 768 MiB and ran
faster. Reproduce the comparison with `python examples/linear_ce.py --token-chunk-size 1024`.

### Fit two distillation heads on one GPU

```sh
coai-bench distill
python examples/tiled_distillation.py --self-distill --method beta_opsd
```

[🎓 Tiled OPD and OPSD](docs/distillation.md) score the full vocabulary from
student and teacher hidden states. On an RTX 3060 Laptop GPU, a synthetic
248,320-class JS workload used **86.74 MiB** of extra allocations under a
112 MiB budget, down from **2,196 MiB**. Median time rose from 55.97 to
261.26 ms. The [📊 measurements](docs/benchmarks/distill-jsd-3060.json)
cover both projections, the loss and student gradients. Model backbones
and sampling are excluded.

### Measure the cost of MoE routing

```sh
coai-bench router --device cuda --layers 40 --tokens 512 --experts 256 --top-k 8 --tile 128 --tile 512 --warmup 3 --repeats 9
```

The [🧮 router loss](docs/router_loss.md) removes the dense one-hot assignment
tensor. On one RTX 3060 Laptop GPU, the same synthetic FP32 balancing loss and
score gradients took **60.00 MiB and 4.07 ms** with pooled counts, down from
521.25 MiB and 8.57 ms. Recomputing 128 rows at a time used **20.38 MiB**
and took 113.56 ms. These [📏 measurements](docs/benchmarks/router-512-3060.json)
cover the auxiliary objective alone. Run `coai-bench router` for a small CPU check.

### Project only masked tokens in diffusion training

```sh
coai-bench denoise
python examples/masked_diffusion.py
```

[🎭 LLaDA and BD3-LM](docs/masked_diffusion.md) can gather corrupted positions
before vocabulary projection. With 128 masked tokens out of 1,024 and a
126,464-class synthetic LLaDA head, the selected-row path took **7.29 ms**
and **185.32 MiB** on one RTX 3060 Laptop GPU. Tiling reduced the extra
peak to **77.89 MiB** at 14.60 ms. The [📏 full projection baseline](docs/benchmarks/llada-3060.json)
took 42.01 ms and 1,482 MiB. These figures include both gradients and exclude
the encoder.

### Fit JEPA regularization in 8 MiB

```sh
coai-bench sigreg
```

[🧩 SIGReg](docs/sigreg.md) checks the loss and feature gradients against
a complex128 reference. On one RTX 3060 Laptop GPU, the full-width CUDA
kernel reduced peak extra allocation from **161.00 to 7.01 MiB**. Median
time increased from 6.45 to 7.70 ms. These [📏 measurements](docs/benchmarks/sigreg-3060.json)
cover the regularizer on synthetic LeWM-shaped inputs. The CPU command
above runs a smaller case without downloading weights.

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

### Train from sampled responses

[✂️ CRISP](docs/privileged_distillation.md) gives only the teacher a
concision instruction. The [training example](examples/privileged_distillation.py)
reports both answer length and correctness.

[📝 Self-Distillation Policy Optimization](docs/sdpo.md) scores a student's
answer twice, with and without feedback. The [🖼️ multimodal example](examples/multimodal_sdpo.py)
samples text, aligns the two contexts and backpropagates through the student.

[🎓 Entropy-aware distillation](docs/advanced_opd.md) selects uncertain
teacher positions for a top-k forward KL term while retaining the student
rollout objective. [🧭 Trajectory-aware policy optimization](docs/advanced_policy.md)
uses prefix likelihoods to weight policy updates. Try the two training
loops with `python examples/advanced_opd.py` and `python examples/advanced_policy.py`.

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

Browse by input or output, then open the matching evaluation package.
[📚 LM](src/coai/models/lm) covers text and sequences.
[🖼️ VLM](src/coai/models/vlm) covers image-only models, image synthesis
and visual prompts with text answers. [🧩 JEPA](src/coai/models/jepa)
keeps predictors together across modalities, with Dreamer as an RSSM baseline.
[🎧 ALM](src/coai/models/alm) covers speech and [🎞️ VG](src/coai/models/vg) generates video.

| Layer | Source | Evaluation |
| --- | --- | --- |
| Text and sequences | [📚 lm](src/coai/models/lm) | [🧪 lm](src/coai/harness/lm) |
| Images and visual language | [🖼️ vlm](src/coai/models/vlm) | [🧪 vlm](src/coai/harness/vlm) |
| Attention algorithms | [🔎 attn](src/coai/nn/attn) | [🧪 attn](src/coai/harness/attn) |
| Device operators | [⚙️ ops](src/coai/ops) | [🧪 ops](src/coai/harness/ops) |
| KV and serving | [🗂️ inference](src/coai/inference) | [🧪 kv](src/coai/harness/kv) |

Try [🖼️ sharing visual KV across questions](examples/mllama_shared_rows.py).
For [🖼️ partially overlapping image sets](docs/mllama_index.md),
run `coai-bench image-index` to compare memory and latency by tile block size.
[🖼️ Aya Vision](docs/aya_vision.md) pairs a SigLIP tower with either Cohere decoder.
Try [a two-image training and generation example](examples/aya_vision.py) or run
`coai-bench aya-vision` to check new image turns, KV eviction and shared answers.

[🧩 Batch the uncached suffixes](docs/aya_suffix.md) of mixed Aya Vision requests.
Run `coai-bench aya-suffix` to compare decoder calls, answer scores, time and
peak allocation on fresh, partially matched and fully cached prompts.
Add `--max-prefix-kv-bytes 32768` to compare a third path that streams
matched history through a reusable tile and reports its memory and latency.

To [🖼️ keep only the final visible tiles](docs/mllama_decode.md) during
text generation, set `compact_decode=True` and compare with `coai-bench image-decode`.
Run `coai-bench image-sharing` to check logits and compare [📊 storage and latency](docs/mllama_image_reuse.md#share-projected-kv-across-rows).

Find a series first, then choose a task. The [🗺️ complete model index](docs/modeling.md#implementation-map)
links each configuration to its implementation. Models initialize with fresh
weights unless you explicitly load a checkpoint.

### JEPA and world models

The [🧩 JEPA collection](src/coai/models/jepa/README.md) brings image, video,
multimodal and action-conditioned predictors together in one source directory.
The [🧪 training harness](src/coai/models/jepa/harness.py) covers prediction, probing and sampling.
Dreamer is included as an RSSM comparison for world modeling.
[🧭 H-JEPA rollouts](docs/gpt_jepa.md#hierarchical-rollouts) covers multi-step training
and separate planning histories at each level.

| What to predict | Implementations | Where to start |
| --- | --- | --- |
| Image regions and representations across views | I-JEPA, LeJEPA | [🖼️ JEPA sources](src/coai/models/jepa) |
| Video regions, features and procedure steps | V-JEPA, V-JEPA 2.1, P-JEPA | [🎞️ Video training](docs/gpt_jepa.md) |
| Next video features from actions and robot states | V-JEPA 2-AC | [🤖 Frame-causal prediction](docs/vjepa2_ac.md) and [🎯 offline planning](docs/vjepa2_ac_planning.md) |
| Next piano sound and control embeddings | Music-JEPA | [🎹 Aligned piano controls](docs/music_jepa.md) |
| Audio, video and language embeddings | MJEPA, VL-JEPA | [🎧 Multimodal learning](src/coai/models/jepa/mjepa) |
| Latent transitions, actions and plans | LeWorldModel (LeWM), LeWAM, H-JEPA | [🧭 Hierarchical planning](src/coai/models/jepa/hjepa) |
| Rewards and continuations in imagined trajectories | DreamerV3 (RSSM baseline) | [🌍 Dreamer](src/coai/models/jepa/dreamer) |

Use `--family jepa` to include the comparison model. Use `--mechanism jepa` to
limit results to joint-embedding predictors. The [🧬 research timeline](docs/lineages.md#predicting-representations)
also covers CPC, LLM-JEPA and the V-JEPA 2 action predictor.

```sh
coai-models --family jepa
coai-models --mechanism jepa --task world_modeling
python examples/world_action.py
```

### GPT and other language models

| Series | Local architectures | Core mechanisms |
| --- | --- | --- |
| [📝 GPT](docs/lineages.md#gpt-implementations-and-evaluation) | [GPT-1](src/coai/models/lm/gpt1), [GPT-2](src/coai/models/lm/gpt2), [GPT-3](src/coai/models/lm/gpt3), [GPT-oss](src/coai/models/lm/gpt_oss) | Post-norm, pre-norm, alternating local layers, routed experts and attention sinks |
| [🇨🇳 Chinese LLMs](docs/lineages.md#chinese-language-model-families) | [MiniMax-M2](docs/minimax_m2.md), [GLM loop study](docs/glm_loop.md), [Qwen2](src/coai/models/lm/qwen2), [Qwen3](src/coai/models/lm/qwen3), [Qwen3 MoE](docs/qwen3_moe.md), [Qwen2.5-VL](docs/qwen2_5_vl.md), [Qwen3-VL](docs/vision_language.md), [Qwen3.5 multimodal](docs/qwen3_5_vl.md), [Qwen3.5 MoE multimodal](docs/qwen3_5_moe_vl.md), [Qwen3.5 dense and MoE text](docs/hybrid_text.md), [DeepSeek-V3](src/coai/models/lm/deepseek_v3), [GLM-4-0414](src/coai/models/lm/glm4), [Kimi K2](src/coai/models/lm/kimi_k2) | GQA, Gated DeltaNet, latent attention, partial RoPE and expert routing |
| [📚 More language models](src/coai/models/lm) | [Cohere and Cohere2](docs/aya_vision.md), BERT, ModernBERT, T5, Llama, [Llama 4 text](docs/llama4_text.md), Gemma, Gemma 2, [Gemma 3 text](docs/gemma3.md), Mistral, Mixtral, CoAI | Encoder, encoder-decoder, sliding windows and configurable decoder layers |

`--family` lists models you can build locally. `--series` adds individual
mechanisms and hosted APIs where available. For example, MiniMax Lightning
and MSA2 are standalone attention layers. Hosted GPT entries require a client.

```sh
coai-models --family gpt --task causal_lm
coai-models --family chinese_llm
coai-models --series chinese_llm --json
coai-models --series gpt
python examples/chinese_decoders.py
```

**Can I load just the language model?** [📦 Check a Qwen index](docs/hybrid_text.md#load-text-from-multimodal-checkpoints)
before downloading weights. Run `python examples/qwen_text_checkpoint.py --public-index`
to audit three public layouts using six JSON files. For local SafeTensors,
check the text parameter budget and load only the language weights on CPU or CUDA.

### Loop Transformers

Compare weight sharing, recurrent state and cache growth with
`coai-models --family loop`. All four models keep independent KV for
each visit to a shared layer. The [🔬 training comparison](docs/loop_training.md)
checks losses and all parameter gradients with and without activation checkpointing.

| Model | What to inspect | Run locally |
| --- | --- | --- |
| [🔁 Huginn](docs/huginn.md) | Input injection, sampled depth and truncated gradients | `python examples/huginn.py` |
| [🔀 Ouro](docs/ouro.md) | Token exit distributions and two stages of gate training | `python examples/ouro.py` |
| [🧠 HRM-Text](docs/recurrent_depth.md) | Repeated low and high stacks | `python examples/hrm_text.py` |
| [🖼️ LoopVL](docs/recurrent_depth.md) | Image prefixes and text continuation | `python examples/loopvl.py` |

### Vision, sequences and generation

| Field | Selected models | Tasks |
| --- | --- | --- |
| [🎧 Audio and language](src/coai/models/alm) | [Moshi](docs/moshi.md), [Mimi adapter](docs/moshi_codec.md) | Overlapping speech streams, text and codec prediction, [interruption replay](docs/duplex.md) |
| [🖼️ Computer vision](src/coai/models/vlm) | ResNet, ViT, MoonViT | Image classification and visual tokenization |
| [📷 Vision and language](src/coai/models/vlm) | [Aya Vision](docs/aya_vision.md), [LLaVA 1.5](docs/llava.md), [LLaVA-NeXT](docs/llava_next.md), [LLaVA-NeXT-Video](docs/llava_next_video.md), [SmolVLM2](docs/smolvlm_video.md), [SmolVLM](docs/smolvlm.md), [InternVL](docs/internvl.md), [Mistral Small](docs/mistral3.md), [Ministral 3](docs/ministral3.md), [Qwen2.5-VL](docs/qwen2_5_vl.md), [Qwen3-VL](docs/vision_language.md), [Qwen3.5 multimodal](docs/qwen3_5_vl.md), [Qwen3.5 MoE multimodal](docs/qwen3_5_moe_vl.md), [PaliGemma and PaliGemma 2](docs/paligemma.md), [Llama 4](docs/llama4.md), [Llama 3.2 Vision](docs/mllama.md), [LoopVL](docs/recurrent_depth.md), [Gemma 3](docs/gemma3.md), [Idefics3](docs/idefics3.md) | Causal, bidirectional and cross-attention, answer training and KV reuse |
| [🌊 Sequence modeling](src/coai/models/lm) | Encoder, Mamba-2, Jamba | Feature encoding, state-space recurrence and hybrid MoE |
| [📚 Text diffusion](src/coai/models/lm) | LLaDA, BD3-LM | Masked text infilling and block generation |
| [🎨 Image diffusion and flow](src/coai/models/vlm) | DiT, JiT | Image denoising and flow integration |
| [🎞️ Video generation](src/coai/models/vg) | [Wan2.1](docs/wan.md) | Causal video VAE, 3D attention and flow matching with precomputed text features |

```sh
coai-models --task audio_text_to_audio
python examples/moshi.py
coai-models --domain vlm --task image_classification
coai-models --task image_text_to_text
python examples/qwen2_5_vl.py
python examples/qwen3_vl.py
python examples/qwen3_5_vl.py
python examples/qwen3_5_moe_vl.py
python examples/hybrid_cache.py
python examples/hybrid_multimodal.py
coai-bench multimodal --choices 4 --frames 4
python examples/aya_vision.py --family cohere2
coai-bench aya-vision
python examples/paligemma.py --text gemma2
coai-bench prefix --family paligemma2 --text-length 256
python examples/mllama.py
coai-bench cross --tokens 128 --chunk-size 32
coai-models --modality video --json
```

```python
from coai import list_architectures

for family in list_architectures(family="jepa", modality="video"):
    print(family.package, family.required, family.tasks)
```

### Reuse an image across questions

[🌿 Resumable text branches](docs/branches.md) let several requests read
one visual prompt. [🌱 Multi-step generation](examples/branch_decode.py) drops
finished rows while retaining the shared prompt for the remaining requests.
Run `coai-bench branches` to compare the KV retained
by each strategy and the memory used while computing the answers.
[⚡ Multi-step GPU measurements](docs/branch_decode.md) compare the
optional CUDA kernel, tiled PyTorch and replicated batched decoding.
Run `coai-bench branch-decode --family qwen2_5_vl --device cuda --decode-backend cuda`.
[📄 Paged answers](docs/branch_pages.md) let siblings share old text KV.
[🎬 Fork a video answer](examples/paged_branches.py), check the required
capacity and retry from an earlier snapshot. Use `coai-bench branch-pages`
to measure copying, reserved storage and decode time separately.
[📷 PaliGemma 2 branches](examples/paligemma_branches.py) preserve the
bidirectional prompt across answer forks. The [🔬 page-table study](docs/page_profile.md)
measures metadata traffic and total decode latency separately for Qwen2.5-VL,
PaliGemma 2 and LoopVL. Run `coai-bench page-profile` for a local comparison.
The [🖼️ Idefics3 example](examples/idefics3.py) trains one step, then
selects a continuation without encoding its images again. The
[🔁 cross-request cache](docs/idefics3_prefix.md) also checks pixel masks.

[🎬 Qwen2.5-VL video edits](docs/qwen2_5_vl.md#reuse-a-video-across-questions)
reuse unchanged temporal groups. Run [🧪 the example](examples/qwen2_5_vl_cache.py)
to compare retiming with changing a frame, then train on sampled feedback.

[🎞️ Qwen3-VL media reuse](docs/qwen3_media_cache.md) retains both final
and intermediate visual features when a timestamp changes. Inspect the
[⏱️ paired measurements](docs/prefix_profile.md) or run
`coai-bench prefix --family qwen3_vl --frames 5 --profile`.

[🪟 Gemma 3](docs/gemma3.md) alternates local and global attention.
Text is causal and each image forms a bidirectional block. Changing a
question after an image can reuse its contextual KV. Editing an earlier
instruction leaves only the independent image projection reusable.
The [📊 prefix measurements](docs/gemma3.md#cross-request-measurements)
show when these savings translate into lower latency.

```console
python examples/gemma3.py
coai-bench prefix --family gemma3 --text-length 128
coai-bench prefix --family loopvl --text-length 128
coai-bench precision --device cuda --dtype bfloat16
```

[🔁 HRM-Text and LoopVL](docs/recurrent_depth.md) reuse Transformer weights
across recurrent calls. Each visit needs its own attention history. In a
[📊 small GPU experiment](docs/benchmarks/loopvl-3060.json) with 384 prompt
positions, increasing the number of logical layers from 4 to 16 increased
KV from 0.75 to 3 MiB. For multiple questions about the same image,
cache the projected patches and rebuild the question-dependent prefix.
Reuse that prefix when scoring multiple answers to the same question.

```console
python examples/hrm_text.py
python examples/loopvl.py
coai-bench recurrent --image-size 32 --text-length 32
```

### Compare KV growth across decoders

The [📊 long-context harness](docs/long_context.md) checks every next-token
score against a full forward pass, compares the final cache tensors and times
only passing lengths. Run [🧩 Qwen3 MoE](examples/qwen3_moe.py) to inspect
expert assignments, then compare KV growth with dense and hybrid decoders.

```sh
python examples/long_context.py
coai-bench long-context --family qwen3_moe --lengths 127 128 129 1024 --chunk-size 128
```

For mixed image sizes, [🖼️ Llama 3.2 Vision](docs/mllama.md) keeps image
keys and values separate from text history. Its [🧮 batch planner](src/coai/harness/vlm/image_batching.py)
groups prompts under a KV budget and restores candidate scores to input order.
When a question swaps one image or changes the order, [🖼️ reuse each image's
cross-attention KV](docs/mllama_image_reuse.md). Run `coai-bench image-reuse`
to compare vision calls, prefill and continuation time on the same requests.
For repeated CPU images, [📷 register the tiles once](docs/mllama_image_reuse.md#register-images-once)
and run `coai-bench image-snapshots` to [📊 measure when registration pays off](docs/mllama_snapshots.md).

Each model has one source directory under `src/coai/models/<domain>/<family>/`.
See the [🗂️ layout guide](docs/architecture.md), [🧰 checkpoint guide](docs/checkpoint_families.md)
and [📐 weight validation notes](docs/packed.md) for migration and compatibility.

## Attention

Explore 40 standalone attention configurations in nine groups. A visibility rule controls
what a query can read. Autoregressive decoding reuses past keys and values.
A depth loop applies shared parameters repeatedly. These choices can coexist.

Run `coai-bench mla` to compare [🗜️ compressed MLA caches](docs/mla_cache.md)
with expanded K/V in DeepSeek-V3 and Kimi K2. In one random-weight DeepSeek-V3
attention layer, the 2,048-token FP32 prefix fell from **320 MiB to 4.5 MiB**.
The [📏 32-token control](docs/benchmarks/mla-short-3060.json) was slower
with compression. Try [🌿 branching a shared prompt](examples/mla_cache.py).

For a tighter memory budget, try [⚙️ native CUDA MLA](docs/mla_cuda.md)
with `coai-bench mla --device cuda --include-cuda`. On an RTX 3060 Laptop GPU,
a 4,096-token FP32 DeepSeek-V3 prefix plus an eight-token append used
24.27 MiB of working memory with the native read and 69.92 MiB with the
eager latent read. Eager finished faster. The [🧪 backward example](examples/mla_backward.py)
checks query, packed memory and weight gradients against an FP64 oracle.

[🔬 Attention Lab](docs/attention_lab.md) checks cached decoding and branched
continuations before measuring prefill latency, one-token decode and cache growth.
Start on CPU or use `--device cuda` to include peak allocations.

```sh
coai-bench attention --lengths 32 128 --operators gqa gqa_masked gdn kda
```

In a [📏 single-layer FP32 GPU run](docs/benchmarks/attention-3060.json), the
Qwen3.5 GQA cache grew by 256 bytes per token. Gated DeltaNet and Kimi Delta
Attention held their caches at 5.50 and 6.25 KiB, with slower PyTorch prefill.
[📊 See the workload and timings](docs/attention_lab.md#one-measured-gpu-workload).

Compare single and batched triangular solves on identical inputs with
[📐 the delta prefill experiment](docs/attention_lab.md#batching-delta-solves).
The report includes peak allocation and gradient checks are available in the
[🧪 solver tests](tests/nn/test_delta_batches.py).

```sh
coai-bench attention --lengths 128 512 --operators gdn_single gdn kda_single kda
```

| Group | Implementations and behavior |
| --- | --- |
| [📐 Scoring](src/coai/nn/attn/additive.py) | Additive and differential attention |
| [🔀 Heads](src/coai/nn/attn/heads.py) | MHA, MQA and GQA |
| [🔒 Causal](src/coai/nn/attn/causal) | Causal, packed-document, prefix LM and ALiBi |
| [↔️ Bidirectional](src/coai/nn/attn/bidirectional) | Full context, block diffusion and PreDiff-LM |
| [⏩ Autoregressive](src/coai/nn/attn/autoregressive) | Projected KV append, learned projections and streaming sinks |
| [🔁 Loop](src/coai/nn/attn/loop) | Fixed, gated and mixture recurrence over depth |
| [🗜️ Latent](src/coai/nn/attn/latent.py) | MLA and Kimi gated MLA |
| [📈 Linear](src/coai/nn/attn/linear) | Kernel features, GLA, retention, Gated DeltaNet, Kimi Delta Attention, Qwen Gated DeltaNet and MiniMax Lightning |
| [🧱 Sparse](src/coai/nn/attn/sparse) | Sliding, dilated, routed and native sparse reads, DeepSeek indexed MLA, CSA, HCA, CSA2 and MiniMax MSA2 |

```sh
coai-attention --group linear
coai-attention --group sparse --json
coai-models --series attention
```

```python
import torch
from coai import build_attention, list_attention

print([entry.key for entry in list_attention("heads")])
layer = build_attention("gqa", dim=64, heads=8, kv_heads=2)
x = torch.randn(2, 16, 64)
assert layer(x).shape == x.shape
```

The [🔬 operator map](src/coai/nn/attn/README.md) explains inputs and state.
Run `coai-attention --json` for constructor arguments, presets and sources.

## Algorithms

These packages can be used independently of the model registry.

[🛠️ Train a tool-using Qwen policy](examples/agent_grpo.py) with assistant-only
loss masks, or [🔎 verify a draft decoder](examples/speculative_decoding.py)
against an independent target. The [📖 guide](docs/agentic_generation.md)
explains token ownership, cache repair and sampling correctness.

| Area | Algorithms and components | Start here |
| --- | --- | --- |
| [📐 Losses](src/coai/losses) | Tiled vocabulary projection, cross entropy, label smoothing, z-loss and soft capping | [📏 Measure memory and gradients](docs/hybrid_text.md#choose-a-loss-under-a-memory-budget) |
| [🧠 Neural layers](src/coai/nn) | RoPE, YaRN, gated feed-forward layers, sparse experts and memory | [🔬 Mechanisms](docs/mechanisms.md) |
| [🔗 Representation learning](src/coai/components) | Contrastive learning, predictive objectives, point clouds and vision-language heads | [🎬 JEPA training](docs/gpt_jepa.md) |
| [🎯 Reinforcement learning](src/coai/rl) | DQN, SAC, TD3, PPO, agentic GRPO, preference losses and on-policy distillation | [📈 Policy objectives](docs/policy.md) |
| [🛠️ Optimization](src/coai/optim) | AdamW, Adafactor, Lion, Muon, NorMuon and Shampoo | [🏋️ Training](docs/training.md) · [🧮 Gram Newton-Schulz](docs/gram_muon.md) |
| [🎛️ Adaptation](src/coai/tuning) | LoRA, DoRA, quantization and calibration | [🧰 Tuning](docs/tuning.md) |
| [⚡ Inference](src/coai/inference) | KV caching, paged decoding, prefix sharing and speculative decoding | [🌊 Streaming](docs/streaming.md) |
| [🔬 Interpretability](src/coai/nn/interpretability) | Top-k sparse autoencoders, cross-layer transcoders and feature ablation | [🧠 Intervene on GPT-oss](docs/interpretability.md) |
| [⚙️ CUDA kernels](src/coai/ops) | Attention, LayerNorm, rotary embeddings and packed MXFP4 experts | [🧮 Hardware and precision](docs/accelerated.md) |
| [🖧 Distributed training](src/coai/distributed) | Tensor, pipeline, context and optimizer-state partitioning | [🗺️ Systems](docs/systems.md) |
| [🧪 Evaluation](src/coai/harness) | Likelihood, generation, regression reports, SGLang and agent tool traces | [📋 Harness](docs/harness.md) |

Run `coai-bench muon` to compare optimizer steps with an FP64 reference.
On one RTX 3060 Laptop GPU, a 16,384 × 512 Kimi K2-shaped matrix took
**10.09 ms and 99 MiB** of extra allocation with one Gram restart, down
from **24.38 ms and 162 MiB** with standard Newton-Schulz. The
[📏 raw report](docs/benchmarks/muon-3060.json) covers one synthetic
optimizer update. See [🧮 the comparison](docs/gram_muon.md) for other shapes.

## Tracking and contributing updates

Use `coai-models --series jepa --json` to follow a research series across
directories. Each record links a source to a local model, a reusable mechanism
or a hosted API. Hosted entries need a client and service access.

See [🧭 development and reproducible contributions](docs/development.md) for experiments and acceptance criteria.
To add a family, follow the [🗂️ source layout](docs/architecture.md#adding-a-family).
Keep the configuration and implementation together, cite the original work
in the code, and add a runnable example and a numerical test. The domain
catalog follows the registered configuration's package automatically.
Keep cross-domain collections and research references in sync with the [🧬 series guide](docs/lineages.md).

```sh
python -m pip install -e ".[test]"
python tools/expand_models.py --check
python tools/update_model_index.py --check
python -m pytest -q
```

[📦 Build and verify a wheel](docs/release.md) · [🧪 Regression tests](tests) · [📜 MIT License](LICENSE)
