# Qwen2.5-VL

Qwen2.5-VL consumes interleaved images, video and text and generates text.
The defaults are small random weights for CPU experiments. The
[offline example](../examples/qwen2_5_vl.py) trains on answer tokens, generates
four tokens per row, reloads a local checkpoint and checks cached choice scores.

## Prepare a prompt

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video

cfg = AutoConfig.for_model("qwen2_5_vl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
pack = Qwen2_5_VLProcessor(cfg)
image = torch.randn(3, 24, 40)
clip = Video(torch.randn(5, 3, 16, 24), seconds_per_grid_ts=2.0)
rows = [[[1], image, [2], clip, [3]], [[4, 5]]]
batch = pack(rows)
logits = model(**batch)
generated = model.generate(**batch, max_new_tokens=4)
answer_ids = generated[:, batch["input_ids"].size(1):]
```

Provide tokenized text segments, normalized CHW images and normalized TCHW
clips. Resize spatial dimensions to multiples of `patch_size * spatial_merge_size`.
The packer repeats the last frame to complete a temporal patch and left-pads
the token rows. The caller handles tokenization, chat templates, normalization,
resizing and frame sampling.

Already processed batches can go directly to the model. Supply integer
`input_ids` of shape `[batch, time]` and an optional binary `attention_mask`.
The remaining tensors are required only for their corresponding media.

| Input | Layout |
| --- | --- |
| `pixel_values`, `pixel_values_videos` | Floating patch matrices of shape `[sum(T*H*W), channels * temporal_patch_size * patch_size**2]` for each modality |
| `image_grid_thw`, `video_grid_thw` | Integer rows of temporal groups, patch height and patch width before merging. Images have one temporal group |
| `second_per_grid_ts` | Seconds per temporal group for each video, defaulting to one. The alias `seconds_per_grid_ts` is also accepted |

Pack each modality in prompt order across rows. Each item occupies a single
vision-start marker, `T*H*W / spatial_merge_size**2` copies of its placeholder,
then a vision-end marker. Pack patches by temporal group, merge cell and
position inside the cell, all in raster order. Flatten each patch as CTHW.

## Vision and position handling

The 3D convolution projects each patch. Local blocks attend within distinct
spatial windows, including smaller windows at image edges. Blocks listed in
`fullatt_block_indexes` see a complete temporal slice. Both paths keep frames
and examples separate. The merger applies per-patch RMSNorm, concatenates
spatial neighbors, projects through a GELU MLP and restores prompt order.

Text uses the same position on all three rotary axes. Visual tokens use
contiguous time, height and width frequency bands. A video group's relative
time is `group_index * int(seconds_per_grid_ts) * tokens_per_second`. This
matches [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py),
which truncates fractional seconds **before** scaling. A half-second interval
therefore assigns all groups the same temporal coordinate. Text resumes one
position beyond the largest coordinate. Padding consumes physical KV slots
without advancing that cursor.

## Training and inference

- `AutoModel` builds `Qwen2_5_VLModel` and returns final hidden states.
  `model.model.inspect(**batch, use_cache=True)` on the generation model also
  exposes `position_ids`, `next_position`, `rope_deltas` and `past_key_values`.
- `Qwen2_5_VLForConditionalGeneration` returns full vocabulary logits.
  `model.loss(**pack(rows, answers=[[6, 7], [8]]))` supervises only the supplied
  answers. Direct labels are unshifted int64 tensors with `-100` for ignored
  targets. Padding and media markers are excluded. Set `vocab_chunk_size`
  to tile the output projection.
- `scores, cache = model.prefill(**batch)` projects each last visible token.
  `scores, child = model.decode(tokens, cache)` accepts one or more text tokens
  per row. Select or repeat rows with `cache.select(indices)`. Keep caches local
  to one model and discard them after weight changes.
- `generate` preserves the padded prompt and masks visual symbols when sampling.
  Greedy decoding is the default. Positive `temperature` enables sampling with
  optional `top_k` and `top_p`. The vision tower runs once per present modality.
- `MultimodalHarness.prepare` and `verify` use independent KV branches to
  compare candidate scores with full teacher forcing.

## Checkpoints and scope

Use `save_pretrained` and `AutoModelForImageTextToText.from_pretrained` with
a local directory. `save_safetensors` writes a Transformers-compatible archive
and accepts `max_shard_bytes`. Dense floating-point checkpoints support both
nested text settings and the [original Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json).
The loader recognizes the older split `visual.*` and `model.layers.*` names
alongside the live 4.57.3 module layout. Quantized checkpoints, extended rotary
scaling and appending media to an existing cache are outside this implementation.

The [technical report](https://arxiv.org/abs/2502.13923) describes the architecture.
The [reference tests](../tests/reference/test_qwen2_5_vl_parity.py) use tiny
random CPU weights and compare vision features, positions, valid logits, KV,
cached decoding, supervised gradients and bidirectional checkpoint exchange.
