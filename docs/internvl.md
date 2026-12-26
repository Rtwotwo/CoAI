# InternVL

CoAI implements the Hugging Face `internvl` image-text family in PyTorch. The native InternVision tower encodes each image tile independently. A spatial pixel unshuffle and two-layer MLP map the resulting patches into the embedding space of a causal Qwen2 or Llama decoder.

## Run a tiny model on CPU

```python
import torch
from coai.models.vision_language.internvl import (
    InternVLConfig, InternVLForConditionalGeneration, InternVLProcessor,
)

cfg = InternVLConfig()
model = InternVLForConditionalGeneration(cfg).eval()
processor = InternVLProcessor(cfg)
rows = [[[1], torch.rand(3, 16, 32), [7]]]
prompt = processor(rows)
tokens = model.generate(**prompt, max_new_tokens=2)
print(tokens[:, prompt["input_ids"].size(1):])
```

The default model has random weights and a 128-token vocabulary. Select the other decoder with `InternVLConfig(text_config={"model_type": "llama"})`. The [CPU example](../examples/internvl.py) trains one step and reuses a cached batch.

## Images and prompts

Pass a batch of rows. Each row interleaves sequences of integer vocabulary IDs and RGB tensors shaped `[3, height, width]`. Use uint8 values in `[0, 255]` or floats in `[0, 1]`. A local tokenizer with `encode(text, add_special_tokens=False)` enables string segments. Supply any chat formatting and special text tokens yourself.

The processor selects a grid of 1 to 12 tiles by aspect ratio. Ties favor a larger grid when the input fills more than half its canvas. It resizes with antialiased bicubic interpolation, emits tiles in row-major order, appends a whole-image thumbnail for multi-tile inputs, and applies ImageNet normalization. Configure `min_patches`, `max_patches`, and `use_thumbnail` on the processor. The thumbnail is additional to the grid limit.

Each image expands to one opening token, a run of image context tokens, and one closing token. The tiny model uses IDs 125, 127, and 126 in that order. The [1B tokenizer](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/tokenizer_config.json) uses 151665, 151667, and 151666. For other vocabularies pass `start_image_token_id` and `end_image_token_id` or a tokenizer exposing those IDs. Prompts are left-padded and may contain multiple images or text alone. Passing `answers=[[8, 2]]` adds the answer to the sequence and produces unshifted labels with `-100` on prompt and padding slots for `model.loss(**batch)`.

## Spatial layout and fusion

For each tile the tower embeds nonoverlapping patches, prepends CLS, adds learned positions, and applies bidirectional attention and MLP residuals with learned channel scales. Optional Q/K RMS normalization acts across the full embedding width before head splitting. The default feature selection removes CLS after the last vision layer. For a downsample ratio of 0.5, each 2 by 2 neighborhood is flattened in row, column, channel order. LayerNorm and two projections with GELU produce one text-width vector per neighborhood.

| Geometry | Tile | Patch | Patch grid | Context tokens per tile |
| --- | --- | --- | --- | --- |
| Tiny | 16 × 16 | 4 × 4 | 4 × 4 | 4 |
| InternVL3-1B-hf | 448 × 448 | 14 × 14 | 32 × 32 | 256 |

The example's wide image yields two tiles plus a thumbnail, so it needs 12 context tokens. For manual inputs, supply normalized `pixel_values` shaped `[total_tiles, channels, height, width]` in batch, image, tile order. Alternatively, reuse `model.get_image_features(pixel_values)` as `image_hidden_states` shaped `[total_tiles, image_seq_length, text_width]`. Every tile must align with a contiguous group of visible context tokens in one row. All-zero tiles are real inputs.

## Inference and training

- `InternVLModel` returns hidden states. `InternVLForConditionalGeneration` returns vocabulary logits. Both expose `inspect` for projected image features, fused hidden states, logical positions, optional decoder diagnostics and KV snapshots.
- `prefill` returns the final visible logits per row and a `MultimodalCache`. `decode` accepts a text suffix and returns logits for every new slot and a fresh cache. A binary attention mask can cover the suffix or the unchanged history plus suffix. Logical positions skip padding. Explicit `position_ids` override them. Physical `cache_position` counts all slots, including padding.
- `MultimodalPrefixCache` accepts processor prompts and a namespace. Each tile has a content key, so the optional projection store can reuse tiles even after preceding text changes. Image reuse counters count tiles, including thumbnails. Explicit position overrides and precomputed features are outside this cache interface.
- `save_pretrained` and `from_pretrained` round-trip native checkpoints strictly. Local dense SafeTensors archives, including sharded Transformers 4.57.3 exports, are supported with the optional weights dependencies. Use `save_safetensors` for interchange.

## Scope and verification

[Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/internvl) dispatches the nested text configuration through AutoModel. CoAI supports full-attention `qwen2` and `llama`. The [published 1B configuration](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/config.json) uses Qwen2 with dynamic NTK RoPE. Inspect its dimensions with `InternVLConfig.released()` and construct the model inside `with torch.device("meta"):` to avoid allocating weights. Dynamic RoPE uses the current call's maximum logical position. Reusable prefix lookup is limited to the base context because longer prompts change the frequencies of earlier keys.

The supported path uses square tiles, the final vision layer and the default CLS removal. Video, custom-code `internvl_chat` checkpoints, quantized weights and chat templating are outside this implementation.

Run `python -m pytest -q tests/models/test_internvl.py tests/reference/test_internvl_parity.py`. The [offline comparisons](../tests/reference/test_internvl_parity.py) use tiny HF-initialized weights, eager and SDPA decoding, padded batches, backward gradients, and sharded checkpoint exchange. The [reference image processor](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/got_ocr2/image_processing_got_ocr2.py) uses Pillow for its CPU resize path. The uint8 comparison allows one intensity level of rounding per channel.
