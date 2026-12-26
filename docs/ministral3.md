# Ministral 3

`Ministral3ForImageTextToText` runs the dense 3B, 8B and 14B Base-2512 image-text architectures in native PyTorch. The family uses the [Mistral3 image pipeline](mistral3.md) and a Ministral 3 decoder. The default configuration is small enough for CPU training and cache tests.

## Start with a tiny model

```python
import torch
from coai.models.vision_language.ministral3 import (
    Ministral3Config, Ministral3ForImageTextToText, Ministral3Processor,
)

config = Ministral3Config()
model = Ministral3ForImageTextToText(config)
processor = Ministral3Processor(config)
rows = [[[1], torch.randn(3, 16, 24), [42]]]
loss = model.loss(**processor(rows, answers=[[63, 2]]))
loss.backward()

model.eval()
prompt = processor(rows)
logits, cache = model.prefill(**prompt)
token = torch.tensor([[63]])
next_logits, extended = model.decode(token, cache)
generated = model.generate(**prompt, max_new_tokens=3)
```

The [CPU example](../examples/ministral3.py) also trains one optimizer step, reuses an image across two prompts, and forks three candidate continuations. Random weights exercise the computation and produce arbitrary IDs.

## Released dimensions

Use `Ministral3Config.released("3b")`, `"8b"` or `"14b"`. For inspection, construct the corresponding model inside `with torch.device("meta")`. Each config and index link below pins a specific revision of Mistral AI's BF16 Base-2512 checkpoint.

| Release | Decoder width | MLP width | Layers | Rotary base | Shared embeddings | Indexed weights | Unique parameters including vision |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 3B [config](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json) · [index](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/model.safetensors.index.json) | 3072 | 9216 | 26 | 10⁶ | Yes | 458 | 3,849,090,048 |
| 8B [config](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/blob/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef/config.json) · [index](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/blob/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef/model.safetensors.index.json) | 4096 | 14336 | 34 | 10⁶ | No | 531 | 8,918,026,240 |
| 14B [config](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/blob/5b0ceedbb42dff466ae60b258ba296f32da51384/config.json) · [index](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/blob/5b0ceedbb42dff466ae60b258ba296f32da51384/model.safetensors.index.json) | 5120 | 16384 | 40 | 10⁹ | No | 585 | 13,945,031,680 |

All three decoders have 32 query heads, eight KV heads, head width 128, full causal attention and a 131,072-token vocabulary. The query projection width is 4096 for every size. The 3B index omits the duplicate LM head. Its BF16 payload size counts the shared matrix once, while its `total_parameters` field counts both uses.

## Images and labels

`Ministral3Processor` reuses CoAI's Mistral3 processor. Pass batched rows of token-ID sequences interleaved with CHW images. The caller supplies tokenization and chat formatting. Normalized floating images must fit the configured side limit and align to the merged stride. The optional uint8 RGB path uses Pillow and NumPy. For exact preprocessing from an external tokenizer or image processor, supply its expanded IDs, attention mask, padded pixels and image sizes directly.

The [released image configuration](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/processor_config.json) uses a 1540-pixel maximum side, 14-pixel patches and a 2 × 2 merge. Pixtral applies 2D RoPE and isolates attention by image. The projector normalizes patch vectors, learns a spatial merge and applies a two-layer GELU projection. Only image ID 10 receives projected cells. Row break 12 and image end 13 keep their text embeddings. Padding uses ID 11.

`pixel_values` has shape [images, channels, height, width] in prompt order and `image_sizes` holds each unpadded height and width. Optional `answers` produce unshifted labels with −100 on prompts and padding. Use `model.loss` for training, `model(**prompt)` for logits and `model.inspect` for projected image features, logical positions and optional decoder diagnostics.

## Long contexts and cache reuse

The [released parameters](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/blob/5b0ceedbb42dff466ae60b258ba296f32da51384/params.json) extend the 16,384-position training window by a factor of 16 to 262,144 positions. YaRN blends interpolated and original frequencies with correction thresholds 32 and 1. Equal `mscale` and `mscale_all_dim` leave the rotary amplitude at one.

After rotation, each query at logical position p receives the multiplier `1 + 0.1 * log(1 + floor(p / 16384))`. Keys and values retain their original scale. This follows [Transformers 5.15.1 attention](https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py). Earlier [5.0.0 code](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/ministral3/modeling_ministral3.py) used physical cache offsets, which can diverge from logical positions in padded rows.

`prefill` returns final visible logits and a request-local cache. Text-only `decode` accepts a suffix mask or a complete mask preserving previous padding. Explicit `cache_position` enumerates contiguous physical slots. `position_ids` can set different nonnegative rotary positions per row. Branches use the same projection and query scaling as ordinary decoding.

`MultimodalPrefixCache` reuses complete image blocks using their dimensions and real pixels. A positive `max_feature_bytes` also reuses independent projections across different text prefixes. Use unlabelled processor prompts with implicit positions and choose a namespace for each sharing boundary.

## Checkpoints and verification

Native `save_pretrained` and `from_pretrained` use `ministral3_vl` with nested `ministral3`. Transformers SafeTensors use the upstream `mistral3` container with nested `ministral3` and `pixtral`. The family loader accepts the pinned sharded naming scheme and current Transformers names. `save_safetensors` exports dense weights. FP8, consolidated Mistral-format archives and tokenizer assets are outside this loader.

The [native tests](../tests/models/test_ministral3.py) compare the full set of weight names and BF16 byte totals against the pinned indexes using meta models. The [offline numerical tests](../tests/reference/test_ministral3_parity.py) run on tiny random CPU weights. Transformers 5.15.1 exercises the actual Ministral 3 decoder, including positions across multiple scaling boundaries. The 4.57.3 suite checks its official YaRN implementation and Mistral3 image-text calculations where the query gain equals one. Neither test suite downloads weights.
