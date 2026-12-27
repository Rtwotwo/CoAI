# Llama 3.2 Vision in CoAI

[Mllama](../src/coai/models/vision_language/mllama) keeps image keys and values
separate from causal text history. An image contributes one marker to text
positions. Its patches occupy a stationary memory read by gated cross-attention
layers. An answer token extends the text history and reuses that memory.

[Training and inference example](../examples/mllama.py) · [Cache tests](../tests/models/test_mllama.py) · [Transformers comparisons](../tests/reference/test_mllama_parity.py)

## Run two questions against one image

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MllamaBatcher, MultimodalHarness

config = AutoConfig.for_model("mllama", text_query_chunk_size=128)
model = AutoModelForImageTextToText.from_config(config).eval()
processor = MllamaProcessor(config)
image = torch.randn(3, 16, 32)
memory = model.prepare_images(**processor.images([[image]]))
for question in ([1, 4, 7], [1, 5, 9, 6]):
    prompt = processor.questions(memory, [question])
    logits, cache = model.prefill(**prompt)
    token = logits.argmax(-1, keepdim=True)
    next_logits, updated = model.decode(token, cache)
    assert updated.memory is memory
    assert updated.length == cache.length + 1
    print(token.item(), updated.kv.nbytes, memory.kv_bytes)
```

The default configuration uses tiny random weights. Both residual gates start
at zero. Image content begins affecting predictions after the attention gate
opens. Run `python examples/mllama.py` for two optimizer updates and a comparison
of candidate scores from shared KV, independent cache branches and teacher forcing.
For actual predictions, supply matching trained weights, a tokenizer, chat formatting
and image normalization. The example does not download weights or process text strings.

## Input and training contract

- The [processor](../src/coai/models/vision_language/mllama/processing_mllama.py)
  takes one list of interleaved token lists and floating CHW tensors per request.
  It fits each normalized image onto a rectangular grid of square tiles, pads
  the canvas and emits row-major tiles. Its tensor interpolation can differ from
  a particular PIL preprocessing pipeline.
- The [vision stack](../src/coai/models/vision_language/mllama/vision.py)
  uses patch and class embeddings, aspect-ratio embeddings, a local stack and
  gated global layers. The selected local block outputs are interleaved by
  feature channel before concatenation with the global output. Compaction
  happens after the vision stack, preserving its full-grid computation.
- Each text token can see the latest group of adjacent image markers already
  encountered. A later image cannot affect earlier text. Text before the first
  image and pure-text rows receive zero cross-attention and zero cross-MLP
  updates. Explicit routes can further restrict visibility.
- `processor(rows, answers=...)` produces unshifted labels with ignored prompts
  and padding. `model.loss(**batch, vocab_chunk_size=32)` predicts supervised
  tokens from their previous valid positions. Train on pixels to preserve
  gradients through the projector and vision tower.
- In evaluation mode `prepare_images` projects the image bank once. Each new
  question starts a fresh text history. Rebuild memory after parameter or
  precision changes. Continuations inherit the last valid route and accept
  only ordinary text tokens. The image marker lies outside the output vocabulary.

## Choose a memory policy

| Setting | What it changes |
| --- | --- |
| `compact_memory=True` | Packs valid tiles up to the largest count per row in this batch. Set it to false to inspect the upstream rectangular layout. |
| `cross_query_chunk_size=256` | Limits the text rows that expand tile visibility into a per-patch cross-attention mask at once. |
| `text_query_chunk_size=128` | Bounds padded SDPA query masks and right-aligns cached suffixes. The default is disabled. Pure square prefill without padding keeps fused causality. |
| `MultimodalHarness.score(..., shared=True)` | Reads shared prompt KV for many candidate answers without copying the entire prefix for each answer. |
| [MllamaImageCache](mllama_image_reuse.md) | Reuses individual image projections across different groups and keeps request visibility independent. |
| `MllamaBatcher` | Groups requests by projected image tiles and text width before stacking input tensors. |

The [tiled causal primitive](../src/coai/nn/attention/autoregressive/tiled.py)
caps the inference mask shape at `[batch, 1, tile_size, keys]`. It computes
queries against keys through the end of each tile. Earlier prefix columns
remain visible. Training may retain several masks for backward. Full attention
diagnostics intentionally use the ordinary path.

### Apply a per-batch prompt budget

Continue with the same model and processor from the first example.

```python
rows = [[[1], image, [7]], [[1, 4, 8]], [image, image, [5, 7]]]
answers = torch.tensor([[[7, 2], [9, 2]], [[3, 2], [4, 2]], [[8, 2], [5, 2]]])
batcher = MllamaBatcher(model, max_batch_size=2, max_kv_bytes=48_000)
for group in batcher.plan(rows):
    print(group.rows, group.text_kv_bytes, group.image_kv_bytes)
scores = batcher.score(rows, answers)
reference = MultimodalHarness(model).teacher_force(processor(rows), answers)
torch.testing.assert_close(scores.log_probs, reference.log_probs, atol=1e-5, rtol=2e-5)
```

The [planner](../src/coai/harness/image_batching.py) sorts requests by tile
count and prompt width. Among contiguous partitions of that order, dynamic
programming minimizes the number of calls, then the total padded KV payload.
An oversized individual request fails before encoding. The scorer drops each
prefix before creating the next and returns scores in input order.

Both byte counts include keys and values, KV heads, head width and element size.
Text uses the number of causal layers times the padded text width. Images use
the cross-layer count times stored tiles times patches per tile, including CLS.
Use native model precision. The budget excludes cache metadata, model weights,
answer suffixes, activation workspaces and allocator overhead.

## Reproduce the measurements

```sh
coai-bench cross --device cuda --tokens 4096 --chunk-size 128 --warmup 2 --repeats 5 --output cross.json
```

The benchmark uses FP32 on a GeForce RTX 3060 Laptop GPU with PyTorch 2.5.1
and CUDA 12.1. Each batch contains four questions of lengths N/4, N, N/4,
N, plus markers. Rows have 1, 4, 1, 4 active tiles respectively. The
benchmark sets nonzero gates and checks logits, KV, image-memory identity
and continuation scores before collecting timings.

| Longest question | Compact image KV | Compact KV and tiled text | Two buckets |
| ---: | ---: | ---: | ---: |
| 128 | 1.85 MiB / 38.79 ms | 1.98 MiB / 41.73 ms | 0.98 MiB / 69.63 ms |
| 1,024 | 46.65 MiB / 55.99 ms | 16.43 MiB / 81.26 ms | 7.67 MiB / 76.87 ms |
| 2,048 | 164.57 MiB / 68.11 ms | 32.11 MiB / 112.66 ms | 16.30 MiB / 119.12 ms |
| 4,096 | 616.14 MiB / 157.60 ms | 63.21 MiB / 203.25 ms | 30.62 MiB / 151.82 ms |

Cells show incremental peak CUDA allocation and median wall time for text
prefill with image memory ready. Buckets also reduce text padding and run
two sequential calls. These measurements exclude planning and image preparation.
For this batch the image KV payload alone is 278,528 bytes on the full grid,
139,264 after compaction and 87,040 across the two buckets. Appending eight
tokens per row adds 24,576 text KV bytes without growing image KV.

[Raw comparison](benchmarks/mllama-tiles-3060.json) · [Earlier untiled run](benchmarks/mllama-3060.json).
The measurements use tiny synthetic inputs. Recheck latency on the target
hardware and workload. Short prompts may see little benefit from tiling.

## Source and compatibility

The architecture follows [Meta Llama 3.2 Vision](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct).
[Meta's multimodal implementation](https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py)
guides the handling of completely invisible image rows. CoAI suppresses both
cross residuals on those rows. The
[Transformers 4.57.3 implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py)
clears the attention mask for empty rows and gates the MLP branch there.
The numerical comparison therefore uses image-first prompts with a visible
image at every position. Separate tests check isolation for hidden images.

Use `AutoModelForImageTextToText.from_pretrained(path)` on local CoAI or
supported unquantized SafeTensors directories. The offline reference suite
compares the image tower, projections, layer caches, logits, gradients and
sharded checkpoints in both directions. Large geometry is checked on the
meta device without pretrained values. Full official weight and end-to-end
tokenizer parity remain unverified.
