# Llama 4 Scout and Maverick

[Text stack](llama4_text.md) · [Vision encoder](../src/coai/models/vision_language/llama4_vl/vision.py) · [Image processor](../src/coai/models/vision_language/llama4_vl/processing_llama4_vl.py) · [Training](../examples/recipe_llama4.py)

## Run the installed package offline

The default configuration uses 128 vocabulary symbols and four text layers.
Pass RGB uint8 images or normalized floating point CHW tensors. Use a
compatible external tokenizer for strings. The example uses synthetic
pixels and token IDs so no model hub, tokenizer or checkpoint is required.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation.prefix import MultimodalPrefixCache

config = AutoConfig.for_model("llama4")
model = AutoModelForImageTextToText.from_config(config).eval()
processor = Llama4Processor(config)
image = torch.rand(3, 16, 32)
prompt = processor([[[1, 3], image, [4]], [[1, 9]]])
cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18,
                              max_namespace_bytes=1 << 19, coalesce_kv=True)
initial = cache.prefill(prompt, namespace="request-owner")
again = cache.prefill(prompt, namespace="request-owner")
assert again.usage.matched_tokens == again.usage.valid_tokens
torch.testing.assert_close(initial.logits, again.logits)
continuation = model.generate(**prompt, max_new_tokens=3, prefix_cache=cache, namespace="request-owner")
print(continuation[:, prompt["input_ids"].size(1):])
```

Use `AutoModelForCausalLM` with `llama4_text` for the standalone decoder.
The joint model uses `llama4`. These names identify different checkpoint
hierarchies. A pure text prompt works with the joint model too.

## Reconcile the four published configurations

| Recipe | Parameters | Tensors | Configured positions | Routed experts | MoE layers |
| --- | ---: | ---: | ---: | ---: | ---: |
| [llama4-scout-17b-16e](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E/blob/62d69dc0a79bb9251fe44d1397ddf34fc23e1068/config.json) | 108,641,793,536 | 1,133 | 262,144 | 16 | 48 |
| [llama4-scout-17b-16e-instruct](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/blob/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json) | 108,641,793,536 | 1,133 | 10,485,760 | 16 | 48 |
| [llama4-maverick-17b-128e](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E/blob/764d2884ed58223ffc67f6904a32d3dc9a6267d7/config.json) | 401,583,781,376 | 1,061 | 262,144 | 128 | 24 |
| [llama4-maverick-17b-128e-instruct](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json) | 401,583,781,376 | 1,061 | 1,048,576 | 128 | 24 |

All rows count the vision tower, connector, all expert tensors and the
vocabulary head. Context lengths come from configurations. They have
not been exercised at release scale. To avoid allocating hundreds of GB,
plan and verify dimensions on the meta device first.

```sh
coai-train list --family llama4
coai-train plan --model llama4-maverick-17b-128e --world-size 8
coai-train verify-llama4
coai-train verify-llama4 --profile llama4-scout-17b-16e --local-dir ./scout
coai-train verify-llama4 --fetch-index --reference
```

Default verification uses the installed shape fingerprints. The optional
local check reads `config.json` and `model.safetensors.index.json` in
the supplied directory. For several profiles use one subdirectory per
profile. `--fetch-index` reads only these two files per pinned Unsloth
mirror. The index proves name coverage and aggregate 16-bit byte counts.
`--reference` compares each shape using Transformers 4.57.3 installed
through the reference extra. Full shard contents and trained model quality
require separate validation.

## From tiles to text

The processor follows [Meta's prompt format](https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md).
It places detail tiles in row-major order, inserts row and column separators,
and appends the overview. A single-tile image needs no duplicate overview.
Each released tile has 144 patch positions. A multi-tile image with D detail
tiles occupies D × 145 + 147 positions including delimiters. A one-tile
image occupies 147. The tiny model uses four positions per tile.

The [encoder and decoder](../src/coai/models/vision_language/llama4_vl/modeling_llama4_vl.py)
follow the [Transformers 4.57.3 implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py).
The encoder uses two-dimensional rotations and spatial merging. The
connector maps the resulting features to text width. `inspect()` returns
the tile encoder output in `image_hidden_states` and its projection in
`projected_image_features`. A request supplying previously projected
features has no encoder output. Only patch slots consume projected vectors.
The visual markers are excluded from text generation and supervised loss.

## Position and cache contract

- RoPE uses the visible cursor. Local chunk boundaries account for leading padding.
  Internal holes still occupy physical columns. Global NoPE temperature uses absolute slots.
- The prefix tree stores visible KV only. Its identities include physical
  positions, so changes in padding can miss the decoder cache while still
  hitting an independent tile projection. `matched_images` counts overviews,
  while projection hits and misses count tiles.
- `decode()` accepts a text suffix. Submit a fresh complete prompt through
  the prefix store to introduce new images. Use separate namespaces for
  unrelated requests. Limits bound resident tensor payloads. Private
  snapshots, weights, activations and allocator overhead require more memory.
- Each local and global layer retains a full history. Chunk masks restrict
  visibility. Very long histories still require memory proportional to length.
  For a mixed batch, reuse the original padding layout when comparing cache outputs.

## Stream images and text

The [live trace](live.md) supports `coai-bench live --family llama4 --local-edits`.
For a [two-session replay](image_edits.md), run `coai-bench image-edits --repeats 1`.
Each tile has a content key for projection reuse and a second key that
also binds its physical columns to the decoder prefix. An image edit can
reuse unchanged detail tiles even when changing padding invalidates KV.
The [text stack](llama4_text.md) offers opt-in top-1 CUDA expert decoding.

## Training and deployment checks

```sh
python examples/llama4.py
python examples/llama4.py --backend cuda --device cuda
python examples/recipe_llama4.py
coai-bench long-context --family llama4_text --chunk-size 64 --lengths 63 64 65 257
```

The training example requires the `weights` extra for local SafeTensors data.
The [recipe](../examples/recipes/llama4_connector.json) freezes both towers
and trains the projection with answer-only tiled cross entropy and decoder
recomputation. Ordered frames become independent images. No temporal encoder
is implied. `llama4-text-debug` uses the text recipe schema. The full-size
connector has 20,971,520 parameters. The trainer keeps all weights resident
on each rank, even when only the connector is optimized.

Select `attention_backend` in the text configuration. Use `eager` for
reference diagnostics, `sdpa` for tiled training and inference, or `cuda`
for NVIDIA inference under `eval()` and disabled gradients. Read the
[split decoding benchmark](split_decode.md) before choosing a backend.

Use `save_pretrained` for a native directory or `save_safetensors` for
an optional sharded export. Both load with the same Auto task factory.
In a tied export the input table represents both names. The loader checks
any duplicated aliases before restoring sharing. Unknown quantized layouts
need explicit conversion. The loader does not distribute shards across devices.
