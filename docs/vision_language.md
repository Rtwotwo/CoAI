# Qwen3-VL and multimodal KV reuse

The dense Qwen3-VL family accepts interleaved text, images and video.
One language head predicts the next text token. The default dimensions are
small enough to run a training step and compare three scoring strategies
on a CPU. The initial weights are random.

- [Model package](../src/coai/models/vision_language/qwen3_vl)
- [Supervision, generation and evaluation example](../examples/qwen3_vl.py)
- [Harness](../src/coai/harness/multimodal.py) and [benchmark](../src/coai/harness/multimodal_benchmark.py)
- [Reference comparisons](../tests/reference/test_qwen3_vl_parity.py) and [cache tests](../tests/harness/test_multimodal.py)

## Run a mixed batch

```sh
python -m pip install -e .
coai-models --domain vision_language --task image_text_to_text
python examples/qwen3_vl.py
```

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video

torch.manual_seed(15)
config = AutoConfig.for_model("qwen3_vl")
model = AutoModelForImageTextToText.from_config(config)
processor = Qwen3VLProcessor(config)
rows = [
    [[1], torch.randn(3, 16, 24), [3, 4]],
    [[2], Video(torch.randn(3, 3, 16, 16), timestamps=[[6], [7]]), [8]],
    [[5, 7, 9]],
]
train = processor(rows, answers=[[5, 8], [4, 1], [3]])
loss = model.loss(**train, vocab_chunk_size=32)
loss.backward()
model.zero_grad(set_to_none=True)

model.eval()
prompt = processor(rows)
output = model.generate(**prompt, max_new_tokens=4)
print(output[:, prompt["input_ids"].size(1):])

harness = MultimodalHarness(model, chunk_size=2)
prefix = harness.prepare(prompt)
answers = torch.tensor([[[5, 8], [4, -100]]]).expand(len(rows), -1, -1)
lengths = answers.ne(-100).sum(-1)
scores = harness.score(prefix, answers, lengths, shared=True)
print(scores.best(), scores.best(length_normalize=True))
report = harness.verify(prompt, answers, lengths)
assert report.passed, report.to_dict()
```

Each row contains lists of text IDs and normalized floating point tensors.
Images use `[channels, height, width]`. Video frames use
`[time, channels, height, width]`. Resize to multiples of
`patch_size * spatial_merge_size` beforehand. The processor repeats the
last frame to fill a temporal patch. Each optional timestamp is a list of
text IDs preceding one temporal group. Provide your own tokenizer, media
reader, resampling, normalization and chat template for a real checkpoint.
Reserve the four media symbols for the processor.

Use `processor(rows, answers=...)` for supervised training. The processor
places -100 outside the answers. The loss performs the one-token shift.
An optional vocabulary tile size avoids materializing the full logits for
training. Build a fresh prompt without answers before evaluation.

## Where the data go

| Stage | Contract |
| --- | --- |
| [Processor](../src/coai/models/vision_language/qwen3_vl/processing_qwen3_vl.py) | Convert each modality into ordered patch rows and a grid of temporal, height and width counts. Emit media spans and a validity mask. |
| [Vision tower](../src/coai/models/vision_language/qwen3_vl/vision.py) | Project temporal patches, interpolate learned spatial embeddings, apply two-axis rotary attention within each frame group and merge spatial cells. |
| [Positions](../src/coai/models/vision_language/qwen3_vl/position.py) | Assign three coordinates per token. Interleave temporal, height and width frequencies. Padding does not advance the cursor. |
| [Decoder](../src/coai/models/vision_language/qwen3_vl/modeling_qwen3_vl.py) | Replace visual placeholder embeddings, add intermediate features after initial decoder blocks and use causal Qwen3 GQA for the whole sequence. |
| [Request state](../src/coai/generation/multimodal.py) | Retain layer keys and values, physical key visibility and a separate logical text cursor per row. |

Physical width includes padding. The next text coordinate follows the
largest occupied coordinate. A prompt with 327 slots in the example
benchmark has 192 visual tokens and resumes text at coordinate 159.
Using the KV length for rotary positions would rotate the suffix incorrectly.

```python
first, cache = model.prefill(**prompt)
tokens = torch.tensor([[10], [11], [12]])
logits, extended = model.decode(tokens, cache)
fork = cache.select(torch.tensor([2, 0, 0]))
assert cache.length + 1 == extended.length
assert fork.next_position.tolist() == cache.next_position[[2, 0, 0]].tolist()
```

The first distribution comes from the final valid prompt token. A call to
`decode` consumes new text IDs and returns predictions after each one.
Use `AutoModel.from_config(config)` for backbone features alone.

## Three ways to score a candidate

Candidates have shape `[batch, choices, time]` with optional positive
lengths of shape `[batch, choices]`. Padding is on the right. The first
token counts toward the conditional likelihood. Length normalization
divides each total by its own number of scored tokens.

1. `teacher_force` repeats the complete visual and text forward pass for
   each alternative. It is the independent numerical baseline.
2. `score` forks the request cache in groups of at most `chunk_size` rows.
   It uses the same decoder as incremental text generation.
3. `score(..., shared=True)` groups up to `chunk_size` choices **per prompt**
   and reads the existing history without a per-choice KV copy. Its
   [attention operator](../src/coai/nn/attention/autoregressive/shared.py)
   computes a private causal suffix and streams shared keys in tiles.
   It merges partial exponential sums after rescaling by their common
   maximum. This path returns scores only. Private attention still takes
   quadratic work in the answer length.

`verify` compares token log probabilities and raw likelihood winners.
Reuse a prepared object only while its exact prompt and model are unchanged.
Identical placeholder IDs can stand for different pixels. Preparing another
prompt creates a separate object. Standard optimizer updates and replacement
of parameters invalidate a prepared prefix. Treat all cached tensors as
read-only and discard them after manual weight edits or precision changes.
The harness toggles evaluation mode temporarily. Coordinate concurrent
training and evaluation outside the harness.

## GPU measurements

[Raw samples](benchmarks/qwen3-vl-sdpa-3060.json) were recorded on an RTX 3060
Laptop GPU with PyTorch 2.5.1+cu121, FP32, one CPU thread and synthetic
inputs. Each measurement uses three warmups and nine timed calls. Each
answer contains eight tokens, with one 64 by 64 image and four video frames
in a single prompt. The two warm paths exclude prefill. Peak bytes count
additional PyTorch allocations over each warm call's starting allocation.

| Prefix slots | Choices | Recompute ms | Prefill + fork ms | Prefill + shared ms | Warm fork ms | Warm shared ms | Warm fork peak bytes | Warm shared peak bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 327 | 1 | 31.13 | 40.86 | 49.44 | 16.11 | 23.26 | 724,992 | 80,384 |
| 327 | 4 | 108.81 | 46.30 | 58.48 | 18.86 | 28.14 | 2,847,744 | 293,888 |
| 327 | 8 | 277.90 | 66.72 | 83.74 | 34.46 | 47.43 | 3,890,688 | 308,224 |
| 2,247 | 8 | 244.45 | 61.40 | 149.55 | 31.93 | 116.55 | 26,957,312 | 308,224 |

On this setup a single answer was quickest with recomputation. Forks were
quicker for several answers. The shared path saved temporary memory at
the cost of additional PyTorch tile launches. In the long case the
persistent prompt KV itself used 1,725,696 bytes. Including prefill, peak
additional allocation reached 28,687,360 bytes for forks and 8,530,432
bytes for shared reads.

The [earlier explicit-mask run](benchmarks/qwen3-vl-3060.json) recorded
56,163,840 bytes during long prefill alone. Letting SDPA handle causality
for an unpadded square prompt reduced this to 8,530,432 bytes. Padding
and multi-token suffixes retain explicit visibility. The two runs were
recorded separately, so compare allocation sizes across runs and use
the same run when comparing latency.
The largest absolute token log probability difference was below 5e-7.
The timings include Python work and synchronization and vary with system
load. These measurements do not predict full-size checkpoint performance.

```sh
coai-bench multimodal --device cuda --choices 8 --text-length 2048 --image-size 64 --frames 4 --chunk-size 4 --warmup 3 --repeats 9 --output long.json
```

The CLI checks agreement before timing and requires a new output file.
Use `--device cpu` to verify the same contract without a GPU. CPU peak
allocation fields are null.

## Interchange and scope

Install `.[weights]` for local floating-point SafeTensors, including
sharded checkpoints. Use `model.save_pretrained(directory)` for native
checkpoints or `model.save_safetensors(directory, max_shard_bytes=...)`
for a new upstream-format directory. Reload either with
`AutoModelForImageTextToText.from_pretrained(directory)`. The loader
validates names and shapes and restores tied projections.

The [technical report](https://arxiv.org/abs/2511.21631),
[public 2B configuration](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json)
and [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_vl)
define the dense architecture target. The [Hydragen paper](https://arxiv.org/abs/2402.05099)
and [FlashInfer cascade description](https://flashinfer.ai/2024/02/02/cascade-inference.html)
motivate the separate shared attention experiment.

```sh
python -m pip install -e ".[reference]"
python -m pytest -q tests/reference/test_qwen3_vl_parity.py tests/models/test_qwen3_vl.py tests/harness/test_multimodal.py tests/nn/test_shared_prefix.py
```

The reference tests use identical tiny weights and check visual projections,
DeepStack taps, positions, valid logits, layer KV, gradients and sharded
exchange. Outputs at padded positions are outside the comparison. The
public 2B geometry has been instantiated on the meta device only. Full
pretrained accuracy, MoE variants and quantized checkpoints are outside
this validation.

## Cross-request prefix reuse

A [bounded prefix tree](../src/coai/generation/prefix/store.py) can look up
matching text blocks and complete media items across independent requests.
Compare [causal and bidirectional prompt policies](paligemma.md) before
enabling it for a new family. A caller must explicitly create the store.

```python
from coai.generation import MultimodalPrefixCache

store = MultimodalPrefixCache(model, max_bytes=4 << 20, block_size=16)
a = harness.prepare(prompt, prefix_cache=store, namespace="local-test")
b = harness.prepare(prompt, prefix_cache=store, namespace="local-test")
assert b.reuse.computed_tokens == 0
print(store.info())
```
