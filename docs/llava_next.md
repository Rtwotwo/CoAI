# LLaVA-NeXT 1.6 with Vicuna

The native `llava_next` family combines a CLIP overview with a grid of higher-resolution detail tiles. A Vicuna/Llama decoder attends to the packed image embeddings and generates text. The runtime uses the existing CoAI LLaVA vision tower, projector and decoder. Transformers is only used for reference tests.

## Quick start

To process a high-resolution image in smaller CLIP calls, see
[bounded AnyRes projection](anyres_budget.md). It covers training,
incremental generation and cross-request reuse.
For the language decoder, see [query tiling and implicit SDPA](anyres_queries.md).
The two limits can be set independently.

Run [the CPU example](../examples/llava_next.py) with `src` on `PYTHONPATH`. It trains on three synthetic prompts, compares direct and cached generation, and replaces the second image of a request. The example uses random tiny weights and token IDs throughout.

```python
import torch

from coai.models.vision_language.llava_next import (
    LlavaNextConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor,
)

config = LlavaNextConfig()
model = LlavaNextForConditionalGeneration(config)
processor = LlavaNextProcessor(config)
wide = torch.randn(3, 11, 28)
tall = torch.randn(3, 35, 30)
rows = [[[1], wide, [6], tall, [8]], [[1], tall, [8]], [[1, 6, 8]]]

train = processor(rows, answers=[[13, 2], [14, 2], [15, 2]])
loss = model.loss(**train, vocab_chunk_size=32, token_chunk_size=3)
loss.backward()

model.eval()
prompt = processor(rows)
scores, cache = model.prefill(**prompt)
logits, extended = model.decode(torch.tensor([[13], [14], [15]]), cache)
generated = model.generate(**prompt, max_new_tokens=4)
suffix = generated[:, prompt["input_ids"].size(1):]
```

A row can mix token sequences, strings with a supplied tokenizer, CHW images and TCHW frame stacks. Include your own BOS, chat delimiters and answer EOS where desired. Frames become independent images in presentation order. The model has no temporal encoder. Both padding sides work, with left padding by default.

- Pass raw RGB as `torch.uint8` for the Pillow and NumPy bicubic preprocessing path. The processor rescales and applies the CLIP mean and standard deviation.
- Floating-point images are already normalized. The differentiable path uses PyTorch bicubic interpolation and antialiasing. Values in the range 0 to 1 receive no automatic rescaling.
- Each answer is appended to the corresponding prompt. The processor returns unshifted `labels` with `-100` on the prompt, image markers and padding. Use `model.loss(**train)` for supervised training or `model.inspect(**train)` for logits, loss and diagnostics. A plain forward call returns logits. `LlavaNextModel` exposes the backbone without the LM head.

## From pixels to token positions

The processor chooses the candidate canvas with the most usable source pixels, then the least wasted area. Ties preserve configuration order. It creates one square overview and centers an aspect-preserving resize on a black canvas. Detail tiles follow the overview in row-major order.

`image_sizes` is an integer tensor of shape `[images, 2]` in original **height, width** order. `pixel_values` has shape `[images, max_tiles, channels, side, side]`. Both follow image occurrence order across rows. Text-only batches omit both fields. The model also accepts `[total_real_tiles, channels, side, side]` with padding removed.

Only real tiles enter CLIP. The released models select layer `-2`, discard the class token and project patches through two linear layers with GELU. The model reassembles the detail tiles into one patch raster, removes equal margins from opposite edges, and appends the learned `image_newline` vector to each retained row. An odd extra patch survives symmetric cropping. A tile with `p` patches per side and a retained detail grid of height `h` and width `w` therefore needs `p² + h × (w + 1)` image markers. The configuration's `image_seq_length` describes the overview alone.

For example, an 11 × 28 image with the tiny defaults uses three tiles and 52 markers. A 35 × 30 image uses five tiles and 72 markers. Two adjacent images can have different lengths. The processor reserves both spans and the model checks each one before scattering features. Budget the expanded sequence, answer and continuation against the text context length.

`model.get_image_features(pixel_values, image_sizes)` returns a matrix per image. To reuse the projection directly, replace `pixel_values` with `image_hidden_states` and keep `image_sizes`. The model accepts the list or the concatenated matrix returned by `inspect`.

## Incremental decoding and prefix reuse

`prefill` selects the last visible token per row. `decode` appends one or more text tokens to a fresh KV snapshot without re-encoding images. Physical cache positions count padded slots. Rotary positions advance with visible tokens. When providing an explicit full attention mask, keep the cached prefix unchanged.

```python
from coai.generation import MultimodalPrefixCache

store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_feature_bytes=1 << 18)
first = store.prefill(prompt, namespace="demo")
edit = processor([[[1], wide, [6], -tall, [8]]])
again = store.prefill(edit, namespace="demo")
assert again.usage.matched_images == (1,)
```

The prefix planner treats a complete image as one block. Its identity includes the original size, selected canvas and real tile contents. Padding on the batch tile axis is excluded. A change in an earlier block invalidates the following causal KV. With a feature budget, unchanged images can still reuse projected matrices at new positions. Reuse is for evaluation with fixed model weights. Submit an unlabelled processor prompt and keep namespaces separate across independent sessions.

## Reuse local image edits

Enable `max_tile_bytes` to store projected CLIP patch matrices independently
of the packed image and text prefix. The three budgets are additive. A tile
hit saves vision work. The changed image and every later text position still
need a new decoder pass. [Run the edit benchmark](anyres.md) to compare
these costs on the same images, including an aspect ratio change.

## Released configurations and evidence

`LlavaNextConfig.released("7b")` and `LlavaNextConfig.released("13b")` construct metadata only. Both use CLIP-L/14 at 336 pixels, a 4,096-position Llama decoder, untied vocabulary matrices with 32,064 rows, image ID 32000, pad ID 0, BOS 1 and EOS 2. Their ordered canvas sizes in tiles are 1 × 2, 2 × 1, 2 × 2, 3 × 1 and 1 × 3.

| Vicuna profile | Layers | Width | Heads / KV heads | MLP | Parameters on meta | Published keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [7B config](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/config.json) | 32 | 4096 | 32 / 32 | 11008 | 7,063,431,168 | [687](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/model.safetensors.index.json) |
| [13B config](https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf/blob/745cfbdb14dfeff9bcc6eb731937102e88ea3024/config.json) | 40 | 5120 | 40 / 40 | 13824 | 13,351,499,776 | [759](https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf/blob/745cfbdb14dfeff9bcc6eb731937102e88ea3024/model.safetensors.index.json) |

The published checkpoint indexes use legacy names including `image_newline`. The native loader maps these to the Transformers 4.57.3 layout, including `model.image_newline`. The full-size checks cover configuration, key sets and parameter counts on meta. Numerical tests use small CPU models with identical weights. They cover RGB preprocessing, non-square inputs, packed features, loss, gradients, logits and layer-by-layer KV across both padding sides.

- [LLaVA-NeXT release announcement](https://llava-vl.github.io/blog/2024-01-30-llava-next/) and [original spatial merge](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py)
- [Transformers 4.57.3 preprocessing](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/llava_next/image_processing_llava_next.py) and [model](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/llava_next/modeling_llava_next.py)
- [Native tests](../tests/models/test_llava_next.py) and [reference tests](../tests/reference/test_llava_next_parity.py)
