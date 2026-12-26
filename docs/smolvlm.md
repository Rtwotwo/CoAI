# SmolVLM

SmolVLM uses a SigLIP vision transformer to encode each image or sampled frame
independently. A pixel shuffle groups neighboring patches. A bias-free linear
layer projects each group into the Llama decoder's embedding space. Frame order
and any timestamp text come from the prompt.

## Run on CPU

With `src` on the Python path, run [the example](../examples/smolvlm.py) to train
on two answers and generate with prefix reuse. The default model uses random
weights and needs only PyTorch. The output IDs illustrate the interface.

```python
import torch
from coai.models.vision_language.smolvlm import (
    SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor,
)

cfg = SmolVLMConfig()
model = SmolVLMForConditionalGeneration(cfg).eval()
processor = SmolVLMProcessor(cfg)
frames = torch.randn(2, 3, 16, 16)
prompt = processor([[[1], frames, [7]]])
ids = model.generate(**prompt, max_new_tokens=2)
print(ids[:, prompt["input_ids"].size(1):])
```

## Prepare a prompt

Each row is an ordered sequence of parts. Supply token IDs as lists, tuples
or one-dimensional integer tensors. Insert individual images as CHW tensors
and sampled frames as TCHW tensors. For text between frames, pass each
normalized frame separately, as in `[[1], frames[0], [8], frames[1], [9]]`.
The processor left-pads rows, including text-only rows, and preserves valid
tokens even when the padding ID also represents EOS.

- Float inputs are normalized views. Smaller views are padded on the right
  and bottom. Reserve all-zero tensors for empty slots.
- A single uint8 RGB image uses the [released image recipe](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/preprocessor_config.json).
  Install the vision extras for Pillow and NumPy. The processor emits row-major
  detail crops followed by the global view. Tiled inputs require a tokenizer.
- A uint8 RGB stack uses two antialiased bicubic resizes and one normalized
  square view per frame. Sample frames before calling the processor. It does
  not open video files or choose a frame rate.

For an instruction checkpoint, supply the matching tokenizer as the second
argument to `SmolVLMProcessor`. Its `encode(text, add_special_tokens=False)`
must recognize the image token. The processor renders image tags and accepts
strings. Supply your own chat formatting, video introduction and delimiters.
For example, `*processor.video(frames, timestamps=[0.0, 1.5])` inside a row
inserts a `Frame from MM:SS` label before each view. Timestamps are in seconds.
Without a tokenizer, single views use bare image markers for synthetic batches.

## Model inputs and training

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | `[batch, time]` | One image marker per projected patch group |
| `attention_mask` | `[batch, time]` | Visible text and image positions |
| `pixel_values` | `[batch, slots, channels, side, side]` | Normalized views in row order |
| `pixel_attention_mask` | `[batch, slots, side, side]` | Binary visibility per pixel |
| `image_hidden_states` | `[views, groups, hidden]` | Packed projections supplied in place of both pixel tensors |

The side must be divisible by `patch_size * scale_factor`. Each nonzero view
needs `(side // patch_size // scale_factor) ** 2` visible markers in its row.
The tower buckets patch positions over the top-left valid rectangle. Any visible
pixel makes a patch valid. Attention excludes padded keys but keeps every
query for the shuffle. A nonzero view with an empty pixel mask still consumes
its markers and uses position zero throughout, with the reference's finite
additive attention bias. When every slot is zero padding, inspection retains
one dummy projection and the text consumes no markers.

`model(**prompt)` returns logits. `model.inspect(**prompt, use_cache=True)`
exposes the final decoder states, projected views, positions and cache.
`model.get_image_features(pixel_values, pixel_attention_mask)` computes reusable
projections. Train with `model.loss(**processor(rows, answers=answers))`.
The processor masks the prompt, images and padding with `-100`. Direct labels
must be unshifted int64 IDs with the same exclusions.

## Decode and reuse

`logits, cache = model.prefill(**prompt)` selects the last visible token in
each row. `logits, updated = model.decode(tokens, cache)` appends ordinary
text. A suffix mask can cover the new tokens or the complete history with
unchanged prefix padding. Optional `cache_position` enumerates consecutive
physical slots starting at the cache length, including padding. Rotary
`position_ids` describe the new tokens. By default only visible tokens advance
each row's logical cursor.

In evaluation mode, `MultimodalPrefixCache` reuses whole views and causal text
blocks. Its projection cache distinguishes changes to either pixels or masks.
Keep each view's markers contiguous for prefix reuse. All frames count as
images in cache statistics. Use a separate namespace for each sharing domain.

## Checkpoints and verification

| Setting | Tiny default | [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json) |
| --- | ---: | ---: |
| Image side / patch side | 16 / 4 | 512 / 16 |
| Vision layers / width | 2 / 32 | 12 / 768 |
| Shuffle factor / markers per view | 2 / 4 | 4 / 64 |
| Llama layers / width | 2 / 64 | 30 / 576 |
| Query heads / KV heads | 4 / 2 | 9 / 3 |
| Vocabulary / image ID | 128 / 127 | 49280 / 49190 |

`SmolVLMConfig.released()` constructs the 256M geometry. The native family tag
is `smolvlm`. The original checkpoint declares `idefics3`. To load that local
directory explicitly, call `SmolVLMForConditionalGeneration.from_pretrained(path)`.
The family accepts that legacy tag for matching 256M and 500M geometries.
Use `SmolVLMConfig.released("500m")` for the
[500M release](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/main/config.json).
It retains the same image grid and uses a 32-layer text decoder with
15 query heads and 5 KV heads. See [connector training](recipes.md) for
a one-step projection update. The 500M checks cover geometry only.
Use `save_pretrained` for native weights or `save_safetensors` for Transformers
interchange. Loading accepts dense floating-point weights.

The [native tests](../tests/models/test_smolvlm.py) check the names and shapes
of all 471 tensors against a digest of the [256M header](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/model.safetensors)
and all 489 tensors against the [pinned 500M header](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/753c1752602b5e739af7a7fa6947a635051897a3/model.safetensors).
These checks cover tensor layout. The [live replay](live.md) separately
checks the 256M model with full weights.
The [offline reference tests](../tests/reference/test_smolvlm_parity.py) compare
the released layout on the meta device and tiny CPU computations against
[Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm).
They cover RGB crops, projected views, logits, gradients, padding, cache
updates and checkpoint interchange. They do not measure pretrained quality.
