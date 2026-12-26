# Idefics3

Idefics3 encodes each image independently with a SigLIP-style vision transformer.
A bias-free projection maps square blocks of neighboring patches to Llama's embedding
width. The decoder sees image blocks and ordinary text in causal prompt order.

Run [the CPU example](../examples/idefics3.py) with `src` on the Python path.
It trains on two short answers and generates from the original prompts with random
weights. The default configuration is intentionally small.

## Preparing inputs

Use the built-in [processor](../src/coai/models/vision_language/idefics3/processing_idefics3.py)
to left-pad a mixed batch. The default offline path accepts pretokenized
segments and normalized CHW tensors up to the configured side. It pads
smaller images on the right and bottom and creates pixel masks.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Idefics3Processor
from coai.harness import MultimodalHarness

config = AutoConfig.for_model("idefics3")
model = AutoModelForImageTextToText.from_config(config).eval()
processor = Idefics3Processor(config)
rows = [[[1], torch.randn(3, 12, 16), [7]], [[1, 4, 5]]]
prompt = processor(rows)
harness = MultimodalHarness(model)
prefix = harness.prepare(prompt)
result = harness.fork(prefix, torch.tensor([[7, 8], [9, 10], [6, 7]]), owners=[0, 1, 0])
cache = result.materialize(model, 2)
assert model.decode(torch.tensor([[11]]), cache)[1].length == prefix.cache.length + 3
```

Install `.[vision]` for uint8 RGB tensors. For a released model pass the
matching tokenizer with `Idefics3Processor(config, tokenizer)`. The caller
supplies chat formatting and any BOS and EOS tokens. Raw RGB preprocessing
uses the [released recipe](https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/preprocessor_config.json)
with two Lanczos resizes, square crops in row-major order and a final global
view. The longest edge defaults to four times the configured side.
`processor.views(rgb)` exposes the crops and the pretokenization image
template. Split images require a tokenizer so row and column tags can be
rendered. The bare markers in the offline example are for synthetic inputs.

For direct calls to the model, prepare these fields.

- `input_ids` has shape `[batch, time]`. Insert one run of `config.image_token_id`
  for each image in prompt order. At the configured resolution the run length is
  `config.image_seq_len`, or `(image_size // patch_size // scale_factor) ** 2`.
  The default 16-pixel square produces four markers. Text can appear between runs.
- `attention_mask` marks visible tokens, including all image markers. Left and right
  text padding are supported. Omit both image tensors for a text-only batch.
- `pixel_values` has shape `[batch, slots, channels, side, side]`. Fill missing slots
  with zeros. An entirely zero image is indistinguishable from padding. Each real
  image consumes the full marker count for the supplied square, whose side must be
  divisible by `patch_size * scale_factor`. Counts are checked separately per row.
- Optional binary `pixel_attention_mask` has shape `[batch, slots, side, side]`.
  Pad smaller images on the bottom and right. A patch with any visible pixel is
  valid. Valid patches must form a nonempty top-left rectangle. The tower buckets
  positions relative to that rectangle and masks padded keys. Padded queries still
  reach the connector, so use consistent pixel padding.

## Training and inference

`Idefics3ForConditionalGeneration(config)(**prompt)` returns dense logits.
Use `model.loss(**prompt, labels=labels)` with aligned int64 targets and set prompt,
image and padding labels to `-100`. The loss uses the preceding visible token and
supports `vocab_chunk_size`. Use `model.model.inspect(**prompt)` to access hidden
states and packed image features. To reuse vision work, pass the result of
`model.get_image_features(pixel_values, pixel_attention_mask)` as `image_hidden_states`
in place of both image tensors, preserving row and image order.

In evaluation mode, `logits, cache = model.prefill(**prompt)` selects the last visible
token per row. `model.decode(tokens, cache)` accepts a text chunk and returns its
logits and a new cache. Positions advance only for visible tokens. For reference
comparisons on padded batches, pass matching explicit positions and compare visible
outputs. The [shared branch interface](branches.md) scores and resumes
independent text extensions of one fused prompt. The [cross-request cache](idefics3_prefix.md)
tracks complete image blocks and keys projected features by pixels and pixel masks.

## Compatibility

`Idefics3Config.released()` describes [Idefics3-8B-Llama3](https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/config.json)
with 169 markers per view. The [meta test](../tests/reference/test_idefics3_processing.py)
checks the names and shapes of all 729 tensors against Transformers 4.57.3.
It allocates no pretrained values. That test module also compares the
resampled RGB tensors, pixel masks, row and column counts and tag strings
for twelve combinations of image shape and target size.

The supported family is `idefics3` with a Llama text stack, dense floating-point
weights and square image canvases. Other SmolVLM configurations and video processing
are outside this scope. CoAI uses its own tensor outputs and cache API. Native
checkpoints and the Transformers 4.57.3 parameter names are supported.

[The offline reference test](../tests/reference/test_idefics3_parity.py) loads all
weights strictly from a tiny random Transformers model and checks projected images,
logits, layer caches, continuation, loss and gradients on CPU. It does not establish
quality or performance on a pretrained checkpoint.

Sources include the [Idefics3 paper](https://arxiv.org/abs/2408.12637) and the
[Transformers 4.57.3 implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py).
