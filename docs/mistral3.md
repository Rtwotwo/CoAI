# Mistral3

`Mistral3ForImageTextToText` implements the [Mistral Small 3.1 image-text architecture](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/config.json) in PyTorch. The family identifier is `mistral3`. Its backbone is `Mistral3Model`. The default configuration uses small random weights suitable for offline CPU tests.

## Run a prompt

```python
import torch
from coai.models.vision_language.mistral3 import (
    Mistral3Config, Mistral3ForImageTextToText, Mistral3Processor,
)

cfg = Mistral3Config()
model = Mistral3ForImageTextToText(cfg).eval()
processor = Mistral3Processor(cfg)
rows = [[[1], torch.randn(3, 16, 24), [42]]]
batch = processor(rows)
generated = model.generate(**batch, max_new_tokens=2)
print(generated[:, batch["input_ids"].size(1):])
```

The [complete CPU example](../examples/mistral3.py) trains on answer tokens and reuses a visual prefix. Generated IDs from random weights have no semantic meaning.

## Prepare inputs

Each row interleaves lists of ordinary token IDs and CHW tensors in reading order. Tokenization, chat templates and BOS/EOS placement belong to the caller. Rows can contain zero, one or several images. The processor reserves the [published control IDs](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/params.json) for images.

- Floating tensors must already be normalized, finite and aligned to `cfg.image_stride`. The stride equals the patch side times the merge factor. It is 8 pixels by default and 28 for the released geometry.
- For uint8 RGB, install the optional vision dependencies Pillow and NumPy. The processor limits the longest edge, rounds each side up to a stride multiple, uses bicubic resizing and applies Pixtral's RGB normalization.
- Text padding defaults to the left. Set `padding_side="right"` on the processor for right padding. Visibility follows the mask even if a real token equals the padding ID.

The processor produces the following tensors. Image tensors are omitted for text-only batches.

| Key | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | B × T | Text with one slot per projected cell and one delimiter per merged row |
| `attention_mask` | B × T | Boolean token visibility |
| `pixel_values` | N × C × H × W | All N images in row order, padded on the right and bottom |
| `image_sizes` | N × 2 | Actual height and width before batch padding |
| `labels` | B × T | Optional unshifted targets from `answers`, with prompt and padding set to −100 |

For a 16 × 24 image at stride 8, the two merged rows expand to `10 10 10 12 10 10 10 13`. Only ID 10 receives a visual vector. The decoder looks up the learned embeddings of the row break (12) and final delimiter (13). Direct model inputs must match the full block for each image in order. Masked media and image blocks split across batch rows are rejected.

## Computation and training

The [Pixtral tower](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py) packs real convolution patches in raster order. Its two rotary coordinates restart per image. Each patch attends bidirectionally to patches in its own image. The [Mistral3 projector](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py) applies RMSNorm, a learned channel-first spatial merge and two linear projections separated by GELU. The native Mistral decoder uses causal grouped-query attention over the fused sequence.

`model(**batch)` returns logits. `model.inspect(**batch, output_hidden_states=True, output_attentions=True)` exposes decoder diagnostics, logical positions and the concatenated projected cells. `model.get_image_features(pixel_values, image_sizes)` returns one matrix per image. Supply their concatenation as `image_hidden_states` with the original `image_sizes` to reuse projections.

```python
model.train()
training = processor(rows, answers=[[31, 2]])
loss = model.loss(**training)
loss.backward()
```

`loss` uses the preceding visible token and supports tiled vocabulary projection through `vocab_chunk_size`. Omitted labels supervise ordinary text. With explicit labels use −100 for ignored targets. The `inspect` loss follows Transformers' adjacent-column shift for supplied labels. Use contiguous left- or right-padded examples with ignored padding when comparing the two.

## Incremental decoding

`logits, cache = model.prefill(**batch)` selects the final visible token of each row. `model.decode(tokens, cache)` appends text and returns logits for every new token plus a new cache. The optional binary mask may cover the suffix or the whole history. Existing visibility cannot change. Physical `cache_position` is a contiguous vector beginning at the previous padded width. Logical rotary positions advance with visible tokens per row. Explicit `position_ids` override them for the current call.

`MultimodalPrefixCache` accepts unlabelled processor batches with implicit positions. It keeps complete image blocks together and fingerprints their real pixels and dimensions. Set `max_feature_bytes` to reuse independent image projections across different text prefixes. Use a separate namespace per sharing boundary. Generation excludes image control IDs and preserves the original padded prompt.

## Checkpoints and scope

`Mistral3Config.released()` describes the published 24B geometry. Use `with torch.device("meta")` to inspect it without allocating the weights. The decoder has 40 layers, 32 query heads, 8 KV heads and an explicit head width of 128. The 24-layer vision tower uses SiLU gating. Supported configurations use one vision feature layer, full causal attention and unscaled text RoPE. [Ministral 3](ministral3.md) uses a separate decoder and YaRN settings. `AutoConfig` checks the nested text model type to select the correct family.

Use `coai-train plan --model mistral-small-24b` to inspect the 24,011,361,280
parameters including vision. The pinned [3.1](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/6422280d08bb8453a133c022ef110d6fdef41559/config.json)
and [3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/95a6d26c4bfb886c58daf9d3f7332c857cb27b43/config.json)
configurations resolve to the same geometry. The recipe keeps one size for both.
Choose the initial weights separately.

Use `save_pretrained` and `from_pretrained` for local native checkpoints. Dense Transformers SafeTensors, including sharded archives, use `save_safetensors` and the same loader. Tokenizer files, quantized weights and Mistral's separate consolidated format are outside this interface.

[Native tests](../tests/models/test_mistral3.py) exercise image isolation, training, strict loading, cache reuse and branches. [Offline comparisons](../tests/reference/test_mistral3_parity.py) require Transformers 4.57.3 and compare tiny randomly initialized image-text models. No released weights are needed.
