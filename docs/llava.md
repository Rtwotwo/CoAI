# LLaVA 1.5

[Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) connects a CLIP vision encoder to a causal language model. CoAI implements the image tower, two-layer projector and fusion in PyTorch and uses its native Llama decoder. The output is text. No tokenizer, weights or remote code are fetched.

Run [the offline example](../examples/llava.py) from the repository root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
python examples/llava.py
```

## Configurations

`LlavaConfig()` uses a 16-pixel square canvas, 16 patch tokens per image and a small grouped-query decoder. The release presets describe the following checkpoints. Construct full-size models only with suitable memory or under `torch.device("meta")`.

| Factory | Llama width | Layers | Heads | Native parameters |
| --- | ---: | ---: | ---: | ---: |
| [`LlavaConfig.released("7b")`](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json) | 4096 | 32 | 32 | 7,063,427,072 |
| [`LlavaConfig.released("13b")`](https://huggingface.co/llava-hf/llava-1.5-13b-hf/blob/main/config.json) | 5120 | 40 | 40 | 13,351,494,656 |

Both use CLIP ViT-L/14 at 336 pixels, 24 vision blocks and 1024 vision channels. Each image occupies 576 ordinary causal sequence positions within the 4096-position context. The image marker is 32000, padding is 32001 and the untied vocabulary has 32064 entries.

`vision_feature_layer=-2` selects the penultimate CLIP block. Index zero denotes the pre-normalized input to the first block. A tuple of indices concatenates channels in the given order. The default strategy drops CLS. Set `vision_feature_select_strategy="full"` to retain it. All checkpoint parameters are present, including the unused CLIP pooling norm. Computation ends at the last selected block. The projector applies a linear map, GELU and a second linear map.

## Training and inference

```python
import torch
from coai.models.vision_language.llava import (
    LlavaConfig, LlavaForConditionalGeneration, LlavaProcessor,
)

cfg = LlavaConfig()
model = LlavaForConditionalGeneration(cfg)
pack = LlavaProcessor(cfg)
first, second = torch.randn(2, 3, 16, 16)
rows = [[[1], first, [4], second, [5]], [[1, 6]]]
batch = pack(rows, answers=[[7, 2], [8, 2]])
model.loss(**batch).backward()

model.eval()
prompt = pack(rows)
next_logits, cache = model.prefill(**prompt)
suffix = torch.tensor([[7, 2], [8, 2]])
logits, extended = model.decode(suffix, cache)
generated = model.generate(**prompt, max_new_tokens=4)
```

Each row interleaves text ID sequences with CHW images. Optional strings require a caller-supplied tokenizer with `encode(text, add_special_tokens=False)`. Supply chat delimiters and BOS explicitly. The [processor](../src/coai/models/vision_language/llava/processing_llava.py) accepts normalized floating-point tensors at the configured resolution. For uint8 RGB it uses Pillow and NumPy for [CLIP bicubic resize, center crop and normalization](https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/preprocessor_config.json). TCHW input represents ordered independent frames. LLaVA 1.5 has no temporal encoder. Frame sampling and timestamps belong to the caller.

Direct inputs use `input_ids[batch,time]`, a binary `attention_mask` and `pixel_values[images,channels,height,width]` in row-major occurrence order. The processor repeats each marker `cfg.image_seq_length` times. Each image requires a contiguous block within its row. Text-only rows consume no images. Supply `image_hidden_states=model.get_image_features(pixels)` instead of pixels to reuse a projected tensor. Its shape is `[images,image_seq_length,text_width]`.

`LlavaModel` returns final hidden states. `LlavaForConditionalGeneration` returns logits, with optional `logits_to_keep` to limit vocabulary projection. Use `inspect` for image features, positions, layer diagnostics, label loss or KV snapshots. Unshifted int64 labels use -100 for ignored tokens. The processor supervises only answer suffixes. The training loss ignores masked positions and image targets and projects supervised locations only. At least one visible next-token target is required. Optional `vocab_chunk_size` and `token_chunk_size` bound the loss workspace.

## Prefix and cache semantics

For [query tiling and implicit SDPA](anyres_queries.md), set `attention_backend="sdpa"` on
`LlavaConfig`. A positive `text_query_chunk_size` bounds query rows per call.

- Both padding sides are supported. Physical KV length includes masked slots. Logical rotary positions count visible tokens, including all image features. For a padded reference run, pass the same explicit position IDs to Transformers using `(mask.long().cumsum(1) - 1).masked_fill(~mask.bool(), 1)`.
- `prefill` returns one vocabulary vector per row at its last visible token. `decode` appends a text suffix and returns a fresh snapshot. A full attention mask must preserve prefix visibility. `cache.select(rows)` can duplicate or reorder rows. `branch_logits` and `branch_prefill` share the fused prefix across text candidates shaped `[batch,choices,time]`.
- `MultimodalPrefixCache` supports complete image boundaries and an independent projection budget. Assign a namespace per isolation domain. Only planned prompt suffixes can introduce more images after a cache hit. Text generation suppresses the image marker and returns the original padded prompt followed by new IDs.

## Checkpoint compatibility

Native `save_pretrained`, `save_safetensors`, `from_pretrained` and `from_state_dict` support local floating-point models. Loading recognizes the [original checkpoint prefixes](https://huggingface.co/llava-hf/llava-1.5-7b-hf/raw/main/model.safetensors.index.json) and the [Transformers 4.57.3 layout](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/modeling_llava.py). Tests use tiny random reference models with identical weights and compare full logits, image features, loss, gradients, and per-layer K/V after padded and chunked decoding. Full release weights have not been evaluated. This implementation covers fixed-grid LLaVA 1.5 and excludes LLaVA-NeXT packing and quantized checkpoints.
