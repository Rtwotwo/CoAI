# Gemma 3 text and image-to-text models

[Text decoder](../src/coai/models/language/gemma3) · [Image model](../src/coai/models/vision_language/gemma3_vl) · [Training example](../examples/gemma3.py) · [Reference tests](../tests/reference/test_gemma3_vl_parity.py)

Gemma 3 changes what a cache can safely reuse. Image patches can attend
to other patches of the same image in both directions. Each text token
can see only earlier positions and itself. A new question **after** a
photograph can reuse the photograph's decoder KV. A change to a header
**before** it can reuse the independently encoded patches, but requires
fresh contextual KV. A fully bidirectional [LoopVL](recurrent_depth.md)
prompt needs fresh KV in both cases.

## Train one step

The image configuration uses a small, randomly initialized model by
default. The separate text class follows the large upstream text defaults.
Use the nested tiny text configuration for CPU experiments.

```python
import torch
from coai import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
from coai import Gemma3Processor, PanAndScan

torch.manual_seed(29)
cfg = AutoConfig.for_model("gemma3")
model = AutoModelForImageTextToText.from_config(cfg)
text_only = AutoModelForCausalLM.from_config(cfg.text_config)
pack = Gemma3Processor(cfg)
image = torch.rand(3, 16, 48)
rows = [[[2, 10], image, [7, 8]], [[2, 4]]]
views = dict(input_format="unit", pan_and_scan=PanAndScan(min_crop_size=12))
batch = pack(rows, answers=[[5, 6, 1], [9, 1]], **views)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss = model.loss(**batch, token_chunk_size=2, vocab_chunk_size=32)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

The inputs are token IDs and channel-first images. Provide BOS, EOS,
chat delimiters and newlines as appropriate for your tokenizer. The
processor accepts normalized float images, unit floats or uint8 pixels.
It uses antialiased bilinear resizing. Different image libraries can give
different pixels. Numerical reference tests start from identical processed
tensors. An unmodified square image contributes one view. In the example,
a 16 by 48 panorama produces a global view plus three strips. Optional
`before_original`, `before_crops` and `between_crops` token lists express
the crop template. Only provided answer tokens have training labels.

## Prefill and answer

```python
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness

model.eval()
cache = MultimodalPrefixCache(
    model, max_bytes=1 << 20, max_feature_bytes=1 << 18, block_size=4,
)
harness = MultimodalHarness(model)
prompt = pack(rows, **views)
state = harness.prepare(prompt, prefix_cache=cache, namespace="experiment-a")
repeat = harness.prepare(prompt, prefix_cache=cache, namespace="experiment-a")
assert repeat.reuse.computed_tokens == 0
print([layer["key"].shape[2] for layer in state.cache.kv.layers])
answers = torch.randint(3, 118, (2, 3, 5))
assert harness.verify(prompt, answers).passed
tokens = model.generate(**prompt, max_new_tokens=4, prefix_cache=cache, namespace="experiment-a")
print(tokens[:, prompt["input_ids"].size(1):])
```

- The model consumes complete image runs. Splitting a bidirectional image
  over successive calls would make the first patches miss future keys.
  A prefix tree treats every image run as a single atomic edge.
- For a window of width W, each local layer retains up to W−1 historical
  positions. The current query accounts for the other position. Keys use
  absolute rotary phases even after eviction. A copy of the surviving
  tail releases the full backing storage. Global layers keep all slots.
- The image model uses compact KV by default. Pass `compact_cache=False`
  to `inspect` for an untrimmed reference. The text model keeps full
  history by default. Use `dataclasses.replace(cfg.text_config,
  compact_cache=True)` for bounded local histories with the text head.
- The tree retains full segments for potential earlier forks and compacts
  each issued request. `cache.info().tensor_bytes` measures tree payload,
  `cache.feature_info().tensor_bytes` measures independent projections,
  and `state.cache.kv.nbytes` measures issued K and V. These quantities
  exclude allocator overhead. None measures peak device memory.
- Use left-padded contiguous prompts, a stable model in evaluation mode
  and a namespace per isolation boundary. Weight updates invalidate
  stored projections and decoder snapshots. Supply a positive
  `max_feature_bytes` to retain independent projections between requests.
  An edited question can only use a contextual prefix whose earlier
  blocks still match. A new header can still hit the projection store.

## Architecture and compatibility

The [technical report](https://arxiv.org/abs/2503.19786) and
[Google configurations](https://github.com/google/gemma_pytorch/blob/main/gemma/config.py)
describe the periodic local and global attention schedule. The
[Transformers 4.57.3 implementation](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/gemma3)
provides the checkpoint layout used for comparison. CoAI implements the
decoder with scaled token lookups, per-head query and key RMS normalization,
two rotary bases, grouped attention and a gated GELU MLP. A reusable
SigLIP encoder produces a patch grid. Average pooling reduces a 64 by 64
grid to 16 by 16 at the published image size. RMS normalization and a
learned linear map produce the text-width vectors.

`Gemma3Config.for_size("4b")`, `"12b"` and `"27b"` construct geometry
presets with padded vocabulary size 262208. Use the actual local
checkpoint configuration when loading weights. The preset tests allocate
parameters on the meta device only. No pretrained Google weights were
used. Fresh CoAI projectors use nonzero Gaussian weights so vision
gradients flow on step one. Loading weights replaces this initialization.

The [text reference](../tests/reference/test_gemma3_text_parity.py) and
[image reference](../tests/reference/test_gemma3_vl_parity.py) use tiny,
identically weighted models. The latter checks eager and SDPA logits,
image features, loss, all parameter gradients, retained keys and values,
several cached extensions and SafeTensors exchange in both directions.
It requires PyTorch 2.6 or newer with Transformers 4.57.3. Checkpoint
support covers local dense floating weights. Tokenizers, quantized
archives and end-to-end pretrained generation quality remain unverified.

## Cross-request measurements

```sh
python examples/gemma3.py
coai-bench prefix --family gemma3 --device cuda --text-length 128 --image-size 32 --block-size 16 --warmup 3 --repeats 10
coai-bench prefix --family loopvl --device cuda --text-length 128 --image-size 32 --block-size 16 --warmup 3 --repeats 10
coai-bench long-context --family gemma3_text --lengths 31 32 33 64 65 --chunk-size 16
```

These are FP32 tiny random models on one RTX 3060 Laptop GPU with PyTorch
2.5.1+cu121. Compare timing within each row. The two models have different
image grids, hidden widths and numbers of logical attention layers.

| Raw report | Prompt slots | Issued KV bytes | Full KV bytes | Fresh median | Exact hit | Changed question | Changed header |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Gemma 3](benchmarks/gemma3-prefix-3060.json) | 149 | 45,824 | 114,432 | 30.04 ms | 9.87 ms | 30.49 ms | 42.09 ms |
| [LoopVL](benchmarks/loopvl-prefix-3060.json) | 195 | 1,597,440 | 1,597,440 | 81.03 ms | 11.62 ms | 91.06 ms | 84.93 ms |

Changing the final two IDs made Gemma 3 recompute the last three slots
at the chosen block size. LoopVL recomputed all 195 slots and reused
the projection. Both exact hits skipped all decoder computation except
the final vocabulary projection. Changing the header reused one image
projection in each model. Lookup, hashing, transfer and reconstruction
costs are included. At this scale, the reduced work on changed questions
did not lower median latency. For BF16 scoring see the separate
[attention precision study](attention_precision.md).
